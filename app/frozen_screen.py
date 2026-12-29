"""Frozen English embeddings and group-held-out label checks.

The encoder is never fitted on the reviewed labels. It is not an independently
certified clean model. Linear probes still learn from potentially noisy labels.
No trigger, poison mask or external test labels enter this module.
"""
from __future__ import annotations

import hashlib
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CACHE = ROOT / 'models/huggingface_http'
MAX_LENGTH = 256
FOLDS = 3
SEED = 17
METHODS = {'frozen_probe', 'frozen_spectral', 'frozen_combined'}


def normalized_group(text: str) -> str:
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def rank_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse] / max(len(values) - 1, 1)


def encode_texts(texts: list[str]) -> tuple[np.ndarray, dict]:
    if not 8 <= len(texts) <= 15000:
        raise ValueError('固定编码器实验当前支持 8 至 15000 条文本。')
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ValueError('固定编码器需要本地 PyTorch 和 Transformers 依赖。') from exc
    started = time.perf_counter()
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL, revision=REVISION, cache_dir=CACHE,
                                          local_files_only=True, use_safetensors=True).to(device).eval()
        model.requires_grad_(False)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        chunks, truncated = [], []
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = texts[start:start + 32]
                lengths = tokenizer(batch, truncation=False, padding=False, return_length=True)['length']
                truncated.extend(int(length) > MAX_LENGTH for length in lengths)
                encoded = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                                    return_tensors='pt').to(device)
                hidden = model(**encoded).last_hidden_state
                mask = encoded.attention_mask.unsqueeze(-1).to(hidden.dtype)
                vectors = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
                chunks.append(vectors.cpu().numpy())
        metadata = {'model': MODEL, 'revision': REVISION, 'encoder_finetuned_on_input': False,
                    'pooling': 'attention-masked mean then L2 normalization', 'max_length': MAX_LENGTH,
                    'device': device, 'truncated_rows': int(sum(truncated)),
                    'truncated_row_indices': [i for i, flag in enumerate(truncated) if flag],
                    'elapsed_seconds': round(time.perf_counter() - started, 3),
                    'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()) if device == 'cuda' else None,
                    'versions': {name: version(name) for name in ('torch', 'transformers', 'numpy', 'scikit-learn')}}
        return np.concatenate(chunks), metadata
    except OSError as exc:
        raise ValueError('本地固定编码器权重或分词器不完整；本工具不会在线上传数据或自动下载模型。') from exc
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError('固定编码器显存不足，请缩小数据集或使用轻量筛查。') from exc
    finally:
        if model is not None:
            del model
        if device == 'cuda':
            torch.cuda.empty_cache()


def score_embeddings(texts: list[str], labels: np.ndarray, features: np.ndarray,
                     variants: np.ndarray | None = None) -> tuple[dict, dict]:
    labels = np.asarray(labels)
    features = np.asarray(features, dtype=float)
    if labels.shape != (len(texts),) or set(labels.tolist()) != {0, 1}:
        raise ValueError('固定编码器核验需要与文本对齐的两个观察标签。')
    labels = labels.astype(int)
    if features.ndim != 2 or features.shape[0] != len(texts) or features.shape[1] < 2 or not np.all(np.isfinite(features)):
        raise ValueError('模型表示无效或与文本数量不匹配。')
    if variants is not None:
        variants = np.asarray(variants, dtype=float)
        if variants.ndim != 3 or variants.shape[0] != len(texts) or variants.shape[2] != features.shape[1] or variants.shape[1] == 0 or not np.all(np.isfinite(variants)):
            raise ValueError('受控变化表示必须与原文本、变化数量和表示维度对齐。')
    groups = np.array([normalized_group(text) for text in texts])
    if any(len(set(groups[labels == label])) < FOLDS for label in (0, 1)):
        raise ValueError('每个标签至少需要 3 组不同文本；重复文本不能跨折核验。')
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    probabilities = np.zeros((len(labels), 2), dtype=float)
    fold_ids = np.full(len(labels), -1, dtype=int)
    fold_summary = []
    variant_support = np.zeros(variants.shape[:2], dtype=float) if variants is not None else None
    with threadpool_limits(limits=4):
        for fold_id, (train, held_out) in enumerate(folds.split(features, labels, groups)):
            if len(set(labels[train])) != 2:
                raise ValueError('分组后某折缺少标签类别，请增加不同文本样本。')
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced',
                                                                        max_iter=500, random_state=SEED))
            probe.fit(features[train], labels[train])
            probabilities[held_out] = probe.predict_proba(features[held_out])
            if variants is not None:
                transformed = variants[held_out]
                variant_probs = probe.predict_proba(transformed.reshape(-1, features.shape[1])).reshape(len(held_out), variants.shape[1], 2)
                variant_support[held_out] = np.take_along_axis(variant_probs, np.broadcast_to(labels[held_out, None, None], (len(held_out), variants.shape[1], 1)), axis=2)[:, :, 0]
            fold_ids[held_out] = fold_id
            fold_summary.append({'fold': fold_id, 'train_rows': len(train), 'held_out_rows': len(held_out),
                                 'overlap_groups': len(set(groups[train]) & set(groups[held_out]))})
        disagreement = 1 - probabilities[np.arange(len(labels)), labels]
        spectral = np.zeros(len(labels), dtype=float)
        for label in (0, 1):
            positions = np.flatnonzero(labels == label)
            centered = features[positions] - features[positions].mean(axis=0, keepdims=True)
            _, _, directions = np.linalg.svd(centered, full_matrices=False)
            raw = np.square(centered @ directions[0])
            spectral[positions] = rank_scores(raw)
    # Equal fixed weights are a candidate, not a tuned or validated optimum.
    scores = {'frozen_probe': disagreement, 'frozen_spectral': spectral,
              'frozen_combined': (rank_scores(disagreement) + spectral) / 2}
    details = {'folds': fold_summary, 'fold_ids': fold_ids.tolist(), 'unique_text_groups': len(set(groups)),
               'observed_label_support': (1 - disagreement).tolist(),
               'spectral_percentile': spectral.tolist(), 'predicted_labels': probabilities.argmax(1).tolist(),
               'probe': {'folds': FOLDS, 'seed': SEED, 'C': 1.0, 'class_weight': 'balanced',
                         'standardization': 'fit on training fold only'},
               'combined_weights': {'label_conflict_rank': 0.5, 'within_label_spectral_rank': 0.5}}
    if variants is not None:
        original_support = 1 - disagreement
        raw_drop = original_support[:, None] - variant_support
        scores['behavior_delta'] = np.maximum(0, raw_drop.max(axis=1))
        scores['behavior_combined'] = (rank_scores(scores['behavior_delta']) + rank_scores(disagreement)) / 2
        details['variant_support'] = variant_support.tolist()
        details['largest_drop_variant'] = raw_drop.argmax(axis=1).tolist()
        details['behavior_definition'] = 'max(0, observed-label support before deletion minus support after deletion); not causal proof'
    return scores, details


def frozen_scores(texts: list[str], labels: np.ndarray, method: str) -> tuple[np.ndarray, list[str]]:
    if method not in METHODS:
        raise ValueError('未知的固定编码器方法。')
    features, metadata = encode_texts(texts)
    scores, details = score_embeddings(texts, labels, features)
    truncated = set(metadata['truncated_row_indices'])
    reasons = []
    for i in range(len(texts)):
        evidence = []
        if method in {'frozen_probe', 'frozen_combined'}:
            evidence.append(f"分组折外核验：未用本组文本训练的线性分类头，对观察标签的支持为 {details['observed_label_support'][i]:.3f}")
        if method in {'frozen_spectral', 'frozen_combined'}:
            evidence.append(f"固定表示类内谱异常分位 {details['spectral_percentile'][i]:.3f}")
        suffix = '；超过256 token的部分未进入模型' if i in truncated else ''
        reasons.append('；'.join(evidence) + suffix + '。英文固定编码器线索，不是投毒概率；标签噪声、正常难例和领域差异也可能命中。')
    return scores[method], reasons
