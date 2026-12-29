"""Resumable single-device training for the existing learned-representation path.

No new detector and no change to frozen research. Only runtime jobs use this
loop. Snapshots include optimizer, sampler cursor and RNG; inference/SVD are
recomputed after training recovery, not falsely advertised as resumed batches.
"""
from contextlib import contextmanager, nullcontext
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np

from checkpoint_io import sha_file


@contextmanager
def deterministic_runtime():
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('确定性训练需要有效的CUBLAS_WORKSPACE_CONFIG。')
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = previous[2:4]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous[4:6]


def local_model_artifacts(model, revision, cache):
    from huggingface_hub import snapshot_download
    directory = Path(snapshot_download(repo_id=model, revision=revision, cache_dir=cache, local_files_only=True))
    names = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt')
    if not all((directory / name).is_file() for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.txt')):
        raise ValueError('缺少本地模型制品；任务不会静默下载或使用pickle权重。')
    artifacts = {name: {'sha256': sha_file(directory / name), 'bytes': (directory / name).stat().st_size}
                 for name in names if (directory / name).is_file()}
    return directory, artifacts


def training_identity(texts, labels, configuration, artifacts):
    import torch
    try:
        process = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=5)
        driver = process.stdout.strip() if process.returncode == 0 else 'unavailable'
    except (OSError, subprocess.TimeoutExpired):
        driver = 'unavailable'
    input_hash = hashlib.sha256(json.dumps({'texts': list(texts), 'labels': [int(x) for x in labels]},
                                          ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    return {'schema': 1, 'input_sha256': input_hash, 'configuration': configuration, 'model_artifacts': artifacts,
            'versions': {name: version(name) for name in ('torch', 'transformers', 'numpy', 'safetensors', 'huggingface-hub')},
            'device': {'name': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
                       'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'driver': driver},
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'), 'precision': configuration.get('execution', {}).get('precision', 'fp32')}


def capture_rng():
    import torch
    numpy_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(saved):
    import torch
    random.setstate(saved['python'])
    state = saved['numpy']
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(saved['torch_cpu'])
    if saved['torch_cuda']:
        torch.cuda.set_rng_state_all(saved['torch_cuda'])


def run_training(model, loader, generator, optimizer, steps, task, identity, *, interval=50, device='cuda', profile=None):
    """A saved cursor refers to completed optimizer updates, with no pending grads."""
    import torch
    from execution_profiles import resolve_profile, microbatch_slices
    profile = profile or resolve_profile()
    timings = {'control_seconds': 0.0, 'batch_fetch_seconds': 0.0, 'optimizer_update_seconds': 0.0, 'checkpoint_seconds': 0.0}
    processed_examples = useful_tokens = padded_tokens = 0
    saved = task.load_training(identity, steps)
    updates, losses, elapsed_before = 0, [], 0.0
    iterator, epoch_generator, consumed = None, None, 0
    if saved is not None:
        updates, losses = saved['updates'], saved['losses']
        if type(updates) is not int or not 0 <= updates <= steps or len(losses) != updates or not np.isfinite(losses).all():
            raise ValueError('训练检查点步数或损失记录无效。')
        consumed = saved['batches_consumed']
        if type(consumed) is not int or not 0 <= consumed <= len(loader):
            raise ValueError('训练检查点采样游标无效。')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        epoch_generator = saved['epoch_generator']
        generator.set_state(epoch_generator)
        iterator = iter(loader)
        for _ in range(consumed):
            next(iterator)
        restore_rng(saved['rng'])
        elapsed_before = saved['training_seconds']
        processed_examples = saved.get('processed_examples', 0)
        useful_tokens = saved.get('useful_tokens', 0)
        padded_tokens = saved.get('padded_tokens', 0)
    resumed = updates
    examples_before = processed_examples
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    last_saved = updates if saved is not None else -1

    def save():
        nonlocal last_saved
        if epoch_generator is None or updates == last_saved:
            return
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'updates': updates,
                 'losses': losses, 'epoch_generator': epoch_generator, 'batches_consumed': consumed,
                 'rng': capture_rng(), 'training_seconds': elapsed_before + time.perf_counter() - started,
                 'processed_examples': processed_examples, 'useful_tokens': useful_tokens, 'padded_tokens': padded_tokens}
        checkpoint_began = time.perf_counter()
        task.save_training(identity, state, steps)
        timings['checkpoint_seconds'] += time.perf_counter() - checkpoint_began
        last_saved = updates

    while updates < steps:
        control_began = time.perf_counter()
        action = task.training_action(updates, steps)
        timings['control_seconds'] += time.perf_counter() - control_began
        if action == 'stop':
            save()
            task.interrupt_training()
        fetch_began = time.perf_counter()
        if iterator is None:
            epoch_generator = generator.get_state().clone()
            iterator = iter(loader); consumed = 0
        try:
            ids, attention, target = next(iterator)
        except StopIteration:
            iterator = None
            timings['batch_fetch_seconds'] += time.perf_counter() - fetch_began
            continue
        timings['batch_fetch_seconds'] += time.perf_counter() - fetch_began
        update_began = time.perf_counter()
        update_loss = torch.zeros((), device=device)
        # All microbatches in one optimizer update use their actual sample share.
        # The smaller final batch is not underweighted by a fixed divide-by-8.
        for batch_ids, batch_mask, target_labels, weight in microbatch_slices(ids, attention, target, profile):
            useful_tokens += int(batch_mask.sum())
            padded_tokens += batch_mask.numel()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16) if profile.precision == 'bf16' else nullcontext():
                loss = model(input_ids=batch_ids.to(device, non_blocking=profile.pin_memory),
                             attention_mask=batch_mask.to(device, non_blocking=profile.pin_memory),
                             labels=target_labels.to(device, non_blocking=profile.pin_memory)).loss
                scaled = loss * weight
            scaled.backward()
            update_loss += scaled.detach().float()
        if not torch.isfinite(update_loss):
            raise ValueError('训练损失不是有限值，停止提交。')
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        losses.append(float(update_loss.detach().cpu()))
        processed_examples += len(target)
        timings['optimizer_update_seconds'] += time.perf_counter() - update_began
        updates += 1; consumed += 1
        # Check cancellation before serializing hundreds of MB, not after.
        control_began = time.perf_counter()
        action = task.training_action(updates, steps)
        timings['control_seconds'] += time.perf_counter() - control_began
        if action == 'stop' or updates % interval == 0 or updates == steps:
            save()
        if action == 'stop':
            task.interrupt_training()
    return losses, {'resumed_from_step': resumed, 'checkpoint_interval_steps': interval,
                    'training_seconds_across_attempts': elapsed_before + time.perf_counter() - started,
                    'checkpoint_format': 'json+safetensors', 'deterministic_runtime': True,
                    'execution_profile': profile.manifest(), 'processed_examples': processed_examples,
                    'processed_examples_this_attempt': processed_examples - examples_before,
                    'useful_tokens': useful_tokens, 'padded_tokens': padded_tokens,
                    'padding_efficiency': useful_tokens / padded_tokens if padded_tokens else None,
                    'timings_this_attempt': timings,
                    'model_artifacts': identity['model_artifacts']}
