"""Bounded JSON + safetensors snapshots; deliberately never use pickle/torch.load.

A database-held manifest digest commits a pair of immutable files. Both files
are verified before decoding; the database is the local trust boundary, not a
signature service. This is process-crash recovery, not power-loss certification.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

MAX_TENSORS_BYTES = 512 * 2**20
MAX_MANIFEST_BYTES = 4 * 2**20


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def paths(directory, snapshot_id):
    if re.fullmatch('[0-9a-f]{32}', snapshot_id) is None:
        raise ValueError('训练检查点编号无效。')
    directory = Path(directory)
    return directory / f'train_{snapshot_id}.json', directory / f'train_{snapshot_id}.safetensors'


def encode_tree(value, tensors, depth=0):
    import torch
    if depth > 32:
        raise ValueError('检查点结构过深。')
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError('仅支持稠密训练状态张量。')
        key = f't{len(tensors)}'
        tensors[key] = value.detach().to('cpu').contiguous().clone()
        return {'type': 'tensor', 'key': key}
    if value is None or type(value) in (bool, int, str):
        return {'type': 'scalar', 'value': value}
    if type(value) is float and math.isfinite(value):
        return {'type': 'scalar', 'value': value}
    if isinstance(value, dict):
        if any(type(key) not in (int, str) for key in value):
            raise ValueError('检查点键必须是整数或字符串。')
        return {'type': 'dict', 'items': [[key, encode_tree(item, tensors, depth + 1)] for key, item in value.items()]}
    if isinstance(value, (list, tuple)):
        return {'type': 'tuple' if isinstance(value, tuple) else 'list',
                'items': [encode_tree(item, tensors, depth + 1) for item in value]}
    raise ValueError(f'不支持的检查点值类型：{type(value).__name__}。')


def decode_tree(value, tensors, depth=0):
    if depth > 32 or not isinstance(value, dict):
        raise ValueError('检查点结构无效。')
    kind = value.get('type')
    if kind == 'scalar':
        scalar = value['value']
        if scalar is None or type(scalar) in (bool, int, str) or (type(scalar) is float and math.isfinite(scalar)):
            return scalar
    elif kind == 'tensor':
        return tensors[value['key']]
    elif kind in ('list', 'tuple'):
        result = [decode_tree(item, tensors, depth + 1) for item in value['items']]
        return tuple(result) if kind == 'tuple' else result
    elif kind == 'dict':
        result = {}
        for key, child in value['items']:
            if type(key) not in (str, int) or key in result:
                raise ValueError('检查点含无效或重复字典键。')
            result[key] = decode_tree(child, tensors, depth + 1)
        return result
    raise ValueError('检查点含未知节点类型。')


def write_snapshot(directory, snapshot_id, identity, state):
    from safetensors.torch import save_file
    manifest_path, tensor_path = paths(directory, snapshot_id)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() or tensor_path.exists():
        raise ValueError('不可覆盖已有训练检查点。')
    tensors = {}
    tree = encode_tree(state, tensors)
    size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    if not tensors or size > MAX_TENSORS_BYTES - MAX_MANIFEST_BYTES:
        raise ValueError('训练检查点为空或超出512MiB单次上限。')
    if shutil.disk_usage(manifest_path.parent).free < size + 64 * 2**20:
        raise ValueError('剩余磁盘不足；保留之前已提交的训练检查点。')
    temporary_tensor = tensor_path.with_suffix('.safetensors.tmp')
    temporary_manifest = manifest_path.with_suffix('.json.tmp')
    try:
        save_file(tensors, str(temporary_tensor))
        with temporary_tensor.open('rb+') as stream:
            os.fsync(stream.fileno())
        tensor_hash = sha_file(temporary_tensor)
        manifest = {'schema': 1, 'snapshot_id': snapshot_id, 'identity': identity,
                    'tensors_sha256': tensor_hash, 'tensors_bytes': temporary_tensor.stat().st_size, 'state': tree}
        raw = json.dumps(manifest, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError('训练检查点清单超出大小上限。')
        with temporary_manifest.open('xb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary_tensor, tensor_path)
        os.replace(temporary_manifest, manifest_path)
        return {'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'tensors_sha256': tensor_hash,
                'bytes': len(raw) + tensor_path.stat().st_size}
    except BaseException:
        # Only remove this invocation's newly created files, never older snapshots.
        for path in (temporary_tensor, temporary_manifest, manifest_path, tensor_path):
            path.unlink(missing_ok=True)
        raise


def read_snapshot(directory, snapshot_id, manifest_hash, identity):
    from safetensors.torch import load
    manifest_path, tensor_path = paths(directory, snapshot_id)
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError('训练检查点清单过大。')
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_hash:
        raise ValueError('训练检查点清单校验失败，拒绝加载。')
    manifest = json.loads(raw)
    if manifest['schema'] != 1 or manifest['snapshot_id'] != snapshot_id or manifest['identity'] != identity:
        raise ValueError('训练检查点输入、环境、模型制品或配置不匹配。')
    size = tensor_path.stat().st_size
    if size != manifest['tensors_bytes'] or not 1 <= size <= MAX_TENSORS_BYTES:
        raise ValueError('训练检查点张量文件大小不匹配。')
    tensor_raw = tensor_path.read_bytes()
    if hashlib.sha256(tensor_raw).hexdigest() != manifest['tensors_sha256']:
        raise ValueError('训练检查点张量校验失败，拒绝加载。')
    return decode_tree(manifest['state'], load(tensor_raw))
