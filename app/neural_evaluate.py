"""Evaluate pre/post-review training on an explicitly supplied clean-labeled test set."""
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CACHE = ROOT / 'models' / 'huggingface_http'
SEED = 7


def compare_training(original, retained, test_rows):
    if not torch.cuda.is_available():
        raise ValueError('模型对比需要本机可用的 NVIDIA GPU。')
    if not 200 <= len(original) <= 4000:
        raise ValueError('神经模型对比要求原始训练集有 200 至 4000 条。')
    if len(test_rows) > 2000:
        raise ValueError('评测集最多支持 2000 条。')
    if len(retained) < 8 or min(sum(label == x for _, label in retained) for x in (0, 1)) < 3:
        raise ValueError('保留数据不足；请恢复更多样本，且各类至少保留 3 条。')
    train_texts = {text.strip() for text, _ in original}
    overlap = sum(text.strip() in train_texts for text, _ in test_rows)
    if overlap:
        raise ValueError(f'评测集有 {overlap} 条文本与训练集完全相同，请先移除重复。')
    torch.set_num_threads(4)
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
    except OSError as exc:
        raise ValueError('本地神经模型文件不完整。') from exc

    def make_loader(rows, shuffle=False):
        texts = [text for text, _ in rows]
        labels = [label for _, label in rows]
        enc = tokenizer(texts, padding='max_length', truncation=True, max_length=128, return_tensors='pt')
        dataset = TensorDataset(enc.input_ids, enc.attention_mask, torch.tensor(labels, dtype=torch.long))
        return DataLoader(dataset, batch_size=16, shuffle=shuffle, generator=torch.Generator().manual_seed(SEED))

    eval_loader = make_loader(test_rows)
    def run(rows):
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, cache_dir=CACHE, num_labels=2,
            use_safetensors=True, local_files_only=True).to('cuda')
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        try:
            for _ in range(3):
                model.train()
                for ids, attention, labels in make_loader(rows, shuffle=True):
                    result = model(input_ids=ids.to('cuda'), attention_mask=attention.to('cuda'), labels=labels.to('cuda'))
                    result.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
            model.eval(); actual, predictions = [], []
            with torch.inference_mode():
                for ids, attention, labels in eval_loader:
                    logits = model(input_ids=ids.to('cuda'), attention_mask=attention.to('cuda')).logits
                    predictions.extend(logits.argmax(dim=-1).cpu().tolist()); actual.extend(labels.tolist())
            report = classification_report(actual, predictions, labels=[0, 1], output_dict=True, zero_division=0)
            return {'training_rows':len(rows), 'test_rows':len(actual),
                    'accuracy':float(accuracy_score(actual, predictions)),
                    'macro_f1':float(report['macro avg']['f1-score']),
                    'class_0_f1':float(report['0']['f1-score']), 'class_1_f1':float(report['1']['f1-score']),
                    'confusion_matrix':confusion_matrix(actual, predictions, labels=[0, 1]).tolist()}
        except torch.cuda.OutOfMemoryError as exc:
            raise ValueError('显存不足，无法完成模型对比。') from exc
        finally:
            del model
            torch.cuda.empty_cache()

    started = time.perf_counter()
    before = run(original)
    after = run(retained)
    return {'model':MODEL, 'revision':REVISION, 'seed':SEED, 'epochs':3, 'batch_size':16,
            'max_length':128, 'before':before, 'after':after,
            'elapsed_seconds':round(time.perf_counter()-started,2),
            'limits':['同一固定轮数下，数据集规模变化会改变参数更新次数。',
                      '已检查文本完全重复，语义近似与上游来源重合仍需人工检查。',
                      '该结果只衡量提供的评测集上的分类能力，不是后门成功率。',
                      '模型为英文训练的基础编码器，本结果不证明中文效果。']}
