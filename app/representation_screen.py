"""Local learned-representation baselines, with no trigger/truth/test inputs.

Spectral scoring derives from Tran et al. (NeurIPS 2018); this small English
text-model adaptation is not a new spectral-defense invention or a CUBE replica.
Training on reviewed labels is intentionally untrusted. All scores are cues.
"""
from __future__ import annotations

import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from execution_profiles import DEFAULT_PROFILE, resolve_profile

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CACHE = ROOT / 'models/huggingface_http'
LAYERS = (2, 4, 6)
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
# Aligned with core.MAX_ROWS so an imported dataset can be screened without a
# hidden second cap. The 200 minimum stays: tiny training sets say nothing.
MAX_TRAIN_ROWS = 15000
METHODS = {'trained_spectral_last', 'trained_spectral_layers'}


def percentile(values):
    values = np.asarray(values, dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse] / max(1, len(values) - 1)


def spectral_signals(features, labels):
    """Class-centered top-PC energy, normalized by that class's mean energy."""
    features, labels = np.asarray(features, dtype=float), np.asarray(labels)
    if features.ndim != 3 or features.shape[0] != len(labels) or features.shape[1] != len(LAYERS):
        raise ValueError('表示必须为样本数×三层×隐藏维度。')
    if features.shape[2] < 2 or not np.isfinite(features).all() or labels.ndim != 1 or set(labels.tolist()) != {0, 1}:
        raise ValueError('表示或二分类观察标签无效。')
    if any(np.sum(labels == value) < 3 for value in (0, 1)):
        raise ValueError('每个观察标签至少需要3条样本。')
    energies = np.zeros(features.shape[:2])
    ranks = np.zeros_like(energies)
    with threadpool_limits(limits=4):
        for label in (0, 1):
            positions = np.flatnonzero(labels == label)
            for layer in range(len(LAYERS)):
                centered = features[positions, layer] - features[positions, layer].mean(axis=0)
                _, singular, directions = np.linalg.svd(centered, full_matrices=False)
                if singular[0] < 1e-12:
                    continue
                raw = (centered @ directions[0]) ** 2
                energies[positions, layer] = raw / raw.mean()
                ranks[positions, layer] = percentile(raw)
    return {'trained_spectral_last': energies[:, -1],
            'trained_spectral_layers': energies.mean(axis=1),
            'trained_spectral_rank': ranks[:, -1]}, energies


def train_local(texts, labels, seed=7, steps=375, *, task=None, execution_profile=DEFAULT_PROFILE):
    """Keep the legacy study path unchanged; runtime jobs opt into safe recovery."""
    if task is not None:
        from training_runtime import deterministic_runtime
        with deterministic_runtime():
            return _train_local(texts, labels, seed, steps, task=task, execution_profile=execution_profile)
    if execution_profile != DEFAULT_PROFILE:
        raise ValueError('性能候选配置须通过持久任务执行，不能静默改变冻结研究。')
    return _train_local(texts, labels, seed, steps)


def _train_local(texts, labels, seed, steps, *, task=None, execution_profile=DEFAULT_PROFILE):
    """Exactly `steps` updates; callers must delete returned model after use."""
    import random
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    labels = np.asarray(labels)
    if not 200 <= len(texts) <= MAX_TRAIN_ROWS or labels.shape != (len(texts),) or set(labels.tolist()) != {0, 1}:
        raise ValueError('本地训练需要200—15000条对齐的二分类样本。')
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError('训练文本不能为空。')
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError('更新步数必须为正整数。')
    if not torch.cuda.is_available():
        raise ValueError('本轮表示研究需要本机CUDA；不会自动调用外部服务。')
    profile = resolve_profile(execution_profile)
    if profile.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('当前GPU不支持BF16；不静默回退或改变已登记协议。')
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    source, artifacts, runtime_metadata = MODEL, {}, {}
    phase_times = {}
    phase_began = time.perf_counter()
    if task is not None:
        from training_runtime import local_model_artifacts
        task.check_running()
        source, artifacts = local_model_artifacts(MODEL, REVISION, CACHE)
    phase_times['artifact_verification_seconds'] = time.perf_counter() - phase_began
    phase_began = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION, cache_dir=CACHE, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=REVISION, cache_dir=CACHE,
                local_files_only=True, use_safetensors=True, trust_remote_code=False, num_labels=2).to('cuda')
    model._yudun_execution_profile = profile
    phase_times['model_loading_seconds'] = time.perf_counter() - phase_began
    optimizer = None
    try:
        phase_began = time.perf_counter()
        lengths = tokenizer(texts, truncation=False, return_length=True)['length']
        encoded = tokenizer(texts, truncation=True, padding='max_length', max_length=MAX_LENGTH, return_tensors='pt')
        data = TensorDataset(encoded.input_ids, encoded.attention_mask, torch.tensor(labels, dtype=torch.long))
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(data, batch_size=profile.effective_batch, shuffle=True, generator=generator,
                            pin_memory=profile.pin_memory)
        phase_times['tokenization_data_seconds'] = time.perf_counter() - phase_began
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        torch.cuda.reset_peak_memory_stats()
        updates, losses = 0, []
        model.train()
        if task is not None:
            from training_runtime import run_training, training_identity
            identity = training_identity(texts, labels, {'model': MODEL, 'revision': REVISION, 'seed': seed,
                       'steps': steps, 'batch_size': profile.effective_batch, 'max_length': MAX_LENGTH,
                       'execution': profile.manifest(),
                       'learning_rate': LEARNING_RATE, 'optimizer': 'AdamW', 'runtime': 'resumable_profiles_v2'}, artifacts)
            losses, runtime_metadata = run_training(model, loader, generator, optimizer, steps, task, identity, profile=profile)
            updates = steps
        else:
            while updates < steps:
                for ids, attention, target in loader:
                    loss = model(input_ids=ids.to('cuda'), attention_mask=attention.to('cuda'), labels=target.to('cuda')).loss
                    if not torch.isfinite(loss):
                        raise ValueError('训练损失不是有限值，停止写入研究结果。')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                    losses.append(float(loss.detach().cpu())); updates += 1
                    if updates == steps:
                        break
        metadata = {'model': MODEL, 'revision': REVISION, 'seed': seed, 'optimizer_steps': updates,
                    'training_rows': len(texts), 'max_length': MAX_LENGTH, 'batch_size': profile.effective_batch,
                    'learning_rate': LEARNING_RATE, 'encoder_finetuned_on_input': True,
                    'truncated_rows': int(sum(length > MAX_LENGTH for length in lengths)),
                    'mean_last_20_losses': float(np.mean(losses[-20:])),
                    'elapsed_seconds': round(time.perf_counter() - started, 3),
                    'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                    'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                    'phase_seconds': phase_times,
                    'gpu': torch.cuda.get_device_name(),
                    'versions': {name: version(name) for name in ('torch', 'transformers', 'numpy', 'scikit-learn')}}
        metadata.update(runtime_metadata)
        model.eval()
        return model, tokenizer, metadata
    except Exception:
        del model
        raise
    finally:
        if optimizer is not None:
            del optimizer
        torch.cuda.empty_cache()


def infer_local(model, tokenizer, texts, representations=False, *, task=None):
    import torch
    predictions, features, lengths = [], [], []
    profile = getattr(model, '_yudun_execution_profile', resolve_profile())
    with torch.inference_mode():
        for start in range(0, len(texts), profile.inference_batch):
            if task is not None:
                task.check_running()
            batch = texts[start:start + profile.inference_batch]
            lengths.extend(tokenizer(batch, truncation=False, return_length=True)['length'])
            encoded = tokenizer(batch, truncation=True, padding=True if profile.dynamic_padding else 'max_length',
                                max_length=MAX_LENGTH, pad_to_multiple_of=8 if profile.dynamic_padding else None,
                                return_tensors='pt').to('cuda')
            # Inference stays FP32 across profiles; only training uses autocast.
            output = model(**encoded, output_hidden_states=representations)
            predictions.extend(output.logits.argmax(1).cpu().tolist())
            if representations:
                features.append(torch.stack([output.hidden_states[layer][:, 0] for layer in LAYERS], dim=1).cpu().numpy())
    return np.asarray(predictions, dtype=int), np.concatenate(features) if features else None, int(sum(n > MAX_LENGTH for n in lengths))


def learned_scores(texts, labels, seed=7, steps=375, *, task=None):
    import torch
    started = time.perf_counter()
    execution_profile = task.execution_profile if task is not None else DEFAULT_PROFILE
    model, tokenizer, metadata = train_local(texts, labels, seed, steps, task=task, execution_profile=execution_profile)
    try:
        if task is not None:
            task.progress('representations', '训练已完成，正在分批提取三层表示。')
        _, features, _ = infer_local(model, tokenizer, texts, representations=True, task=task)
        if task is not None:
            task.check_running()
            task.progress('spectral_scoring', '正在计算类内谱线索；该线性代数步骤结束后检查取消。')
        scores, energies = spectral_signals(features, labels)
        metadata.update({'layers': list(LAYERS), 'pooling': 'CLS',
                         'scoring': 'within-observed-label top-PC squared projection / mean projection energy',
                         'total_seconds': round(time.perf_counter() - started, 3)})
        return scores, energies, metadata
    finally:
        del model
        torch.cuda.empty_cache()


def representation_scores(texts, labels, method, *, task=None):
    if method not in METHODS:
        raise ValueError('未知的训练后表示方法。')
    scores, energies, metadata = learned_scores(texts, labels, task=task)
    reasons = [f'本地英文模型微调后类内谱能量：第2/4/6层 {a:.3f}/{b:.3f}/{c:.3f}；'
               '以同标签平均能量归一化，不是投毒概率。模型也可能学会污染；正常少数群体可能命中。'
               '仅前128 token参与分析。' for a, b, c in energies]
    return scores[method], reasons, metadata
