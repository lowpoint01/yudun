"""Experimental CUBE-inspired screening with a local English transformer.

This adaptation is not the original CUBE implementation and does not know any poison ground truth.
"""
from pathlib import Path
import random

import numpy as np
from sklearn.cluster import HDBSCAN
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CACHE = ROOT / 'models' / 'huggingface_http'


def neural_cluster_scores(texts, labels, hybrid=False):
    if len(texts) < 200 or len(texts) > 15000:
        raise ValueError('神经表征筛查当前要求 200 至 15000 条样本。')
    if not torch.cuda.is_available():
        raise ValueError('神经表征筛查需要本机可用的 NVIDIA GPU。')
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    torch.set_num_threads(4)
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True,
            use_safetensors=True, num_labels=2).to('cuda')
    except OSError as exc:
        raise ValueError('本地神经模型文件不完整，请先准备模型权重。') from exc
    encoded = tokenizer(texts, truncation=True, padding='max_length', max_length=128, return_tensors='pt')
    dataset = TensorDataset(encoded.input_ids, encoded.attention_mask, torch.tensor(labels, dtype=torch.long))
    generator = torch.Generator().manual_seed(7)
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    try:
        for _ in range(3):
            model.train()
            for ids, attention, y in train_loader:
                out = model(input_ids=ids.to('cuda'), attention_mask=attention.to('cuda'), labels=y.to('cuda'))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        chunks = []
        loss_chunks = []
        with torch.inference_mode():
            for ids, attention, batch_labels in DataLoader(dataset, batch_size=16, shuffle=False):
                out = model(input_ids=ids.to('cuda'), attention_mask=attention.to('cuda'), output_hidden_states=True)
                chunks.append(out.hidden_states[-1][:, 0, :].cpu().numpy())
                loss_chunks.append(torch.nn.functional.cross_entropy(out.logits, batch_labels.to('cuda'), reduction='none').cpu().numpy())
        features = np.concatenate(chunks)
        losses = np.concatenate(loss_chunks)
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError('显存不足；请缩小样本量，或选择轻量筛查方法。') from exc
    finally:
        del model
        torch.cuda.empty_cache()
    reduced = UMAP(n_components=10, min_dist=0, random_state=7, n_jobs=1).fit_transform(features)
    groups = HDBSCAN(min_samples=100, min_cluster_size=5).fit_predict(reduced)
    scores = np.zeros(len(labels), dtype=float)
    reasons = [''] * len(labels)
    # Equal losses receive an equal percentile; no poison label enters this ranking.
    values, inverse, counts = np.unique(losses, return_inverse=True, return_counts=True)
    loss_rank = (np.cumsum(counts) - (counts + 1) / 2)[inverse] / max(len(labels) - 1, 1)
    for label in (0, 1):
        positions = np.flatnonzero(labels == label)
        values, counts = np.unique(groups[positions], return_counts=True)
        cluster_sizes = dict(zip(values.tolist(), counts.tolist()))
        largest = max(cluster_sizes, key=cluster_sizes.get)
        for idx in positions:
            cluster = int(groups[idx])
            size = cluster_sizes[cluster]
            if hybrid:
                scores[idx] = (2 if cluster != largest else 0) + float(loss_rank[idx])
                reasons[idx] = (f'神经聚类 {cluster}：同标签群体 {size}/{len(positions)} 条；'
                                f'训练损失排序分位 {loss_rank[idx]:.3f}。非主簇优先。'
                                '少数群体与困难样本也可能正常。')
            else:
                scores[idx] = 1 - size / len(positions)
                reasons[idx] = (f'神经表示聚类 {cluster}：同标签中该群体 {size}/{len(positions)} 条。'
                                '小群体可能包含正常少数样本，不等同于投毒。')
    return scores, reasons
