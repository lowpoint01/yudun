"""Local trusted-workspace backups, with SQLite snapshot and registered artifacts.

No model loading, archive extraction, live-database replacement, or automatic
job replay. Hashes detect corruption, not a malicious local administrator.
"""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import tempfile
import time

from checkpoint_io import sha_file, MAX_MANIFEST_BYTES, MAX_TENSORS_BYTES
from resource_lock import exclusive

MAX_FILES = 10000
MAX_TOTAL_BYTES = 32 * 2**30
MAX_DATABASE_BYTES = 2 * 2**30
MEMBER = re.compile(r'review\.sqlite3|jobs/[0-9a-f]{32}/(?:scores\.json|(?:runs/[a-z0-9_]{1,64}/)?train_[0-9a-f]{32}\.(?:json|safetensors))')
SHA = re.compile(r'[0-9a-f]{64}')
TABLES = {'datasets', 'records', 'events', 'evaluations', 'evaluation_versions', 'event_details',
          'jobs', 'job_events', 'workers', 'training_snapshots', 'training_heads', 'evaluation_inputs', 'evaluation_runs'}


def plain_path(path):
    path = Path(os.path.abspath(path))
    for item in (path, *path.parents):
        if item.is_symlink() or (item.exists() and getattr(item.lstat(), 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('备份与恢复路径不可经过符号链接或重解析点。')
    return path


def member(root, name):
    if not isinstance(name, str) or MEMBER.fullmatch(name) is None:
        raise ValueError('备份成员路径无效。')
    path = plain_path(root / name)
    if not path.is_file():
        raise ValueError(f'缺少已登记文件：{name}')
    return path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def read_json(path, maximum=MAX_MANIFEST_BYTES):
    if path.stat().st_size > maximum:
        raise ValueError('JSON清单超过大小上限。')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('清单含重复键。')
            result[key] = value
        return result
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def readonly(database):
    db = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA trusted_schema=OFF')
    db.execute('PRAGMA query_only=ON')
    return db


def validate_database(db):
    if [row[0] for row in db.execute('PRAGMA integrity_check')] != ['ok'] or db.execute('PRAGMA foreign_key_check').fetchone():
        raise ValueError('数据库完整性或外键检查失败。')
    schema = list(db.execute("SELECT name,type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
    if not TABLES.issubset({row['name'] for row in schema if row['type'] == 'table'}):
        raise ValueError('工作区未完成当前版本迁移；先用当前程序正常打开一次。')
    if any(row['type'] in ('view', 'trigger') for row in schema):
        raise ValueError('备份数据库含本应用不使用的视图或触发器。')
    # Older backups predate source retention; do not mutate their hashed database.
    if 'dataset_sources' not in {row['name'] for row in schema if row['type'] == 'table'}:
        for row in db.execute("SELECT d.detail_json FROM events e JOIN event_details d ON d.event_id=e.id WHERE e.action='import'"):
            if json.loads(row['detail_json']).get('raw_preserved') is True:
                raise ValueError('已登记原始文件但缺少溯源表，拒绝降级为旧备份。')
        return
    # Source bytes live inside the same SQLite snapshot, not an untracked side file.
    from core import dataset_provenance
    for row in db.execute('SELECT id FROM datasets'):
        dataset_provenance(db, row['id'], verify=True)


def registered_files(db):
    files = {}
    def add(name, digest):
        if MEMBER.fullmatch(name) is None or not isinstance(digest, str) or SHA.fullmatch(digest) is None:
            raise ValueError('数据库含无效的已登记制品路径或摘要。')
        if name in files and files[name] != digest:
            raise ValueError('数据库中的制品摘要相互冲突。')
        files[name] = digest
        if len(files) >= MAX_FILES:
            raise ValueError('备份文件数超过上限。')
    snapshots = {}
    for row in db.execute('SELECT * FROM training_snapshots'):
        if not isinstance(row['scope'], str) or re.fullmatch('[a-z0-9_]{1,64}', row['scope']) is None:
            raise ValueError('数据库中的训练scope无效。')
        prefix = f"jobs/{row['job_id']}/" + (f"runs/{row['scope']}/" if row['scope'] != 'main' else '')
        base = prefix + f"train_{row['snapshot_id']}"
        add(base + '.json', row['manifest_sha256']); add(base + '.safetensors', row['tensor_sha256'])
        snapshots[row['job_id'], row['scope'], row['snapshot_id']] = row['manifest_sha256']
    for row in db.execute('SELECT * FROM training_heads'):
        if snapshots.get((row['job_id'], row['scope'], row['snapshot_id'])) != row['manifest_sha256']:
            raise ValueError('训练检查点头未指向已登记快照。')
    for row in db.execute('SELECT * FROM jobs'):
        if row['checkpoint_hash']:
            add(f"jobs/{row['id']}/scores.json", row['checkpoint_hash'])
        if row['training_checkpoint_id'] and snapshots.get((row['id'], row['training_scope'], row['training_checkpoint_id'])) != row['training_checkpoint_hash']:
            raise ValueError('任务训练指针未指向已登记快照。')
    for table, value, digest in (('evaluation_inputs', 'payload_json', 'payload_sha256'), ('evaluation_runs', 'result_json', 'result_sha256')):
        for row in db.execute(f'SELECT {value},{digest} FROM {table}'):
            if hashlib.sha256(row[value].encode('utf-8')).hexdigest() != row[digest]:
                raise ValueError('评估输入或已完成子运行摘要校验失败。')
    return files


def validate_artifacts(root, expected):
    for name, expected_hash in expected.items():
        path = member(root, name)
        size = path.stat().st_size
        maximum = MAX_TENSORS_BYTES if name.endswith('.safetensors') else 16 * 2**20 if name.endswith('scores.json') else MAX_MANIFEST_BYTES
        if not 1 <= size <= maximum or sha_file(path) != expected_hash:
            raise ValueError(f'已登记制品大小或摘要校验失败：{name}')
        if name.endswith('.json') and not name.endswith('scores.json'):
            metadata = read_json(path)
            tensor_name = name[:-5] + '.safetensors'
            snapshot_id = path.stem.removeprefix('train_')
            if (metadata.get('schema') != 1 or metadata.get('snapshot_id') != snapshot_id or
                metadata.get('tensors_sha256') != expected.get(tensor_name) or
                metadata.get('tensors_bytes') != member(root, tensor_name).stat().st_size):
                raise ValueError('快照清单与数据库登记的张量不一致。')


def copy_checked(source, destination, expected_hash=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open('rb') as src, destination.open('xb') as dst:
        for chunk in iter(lambda: src.read(2**20), b''):
            digest.update(chunk); dst.write(chunk)
        dst.flush(); os.fsync(dst.fileno())
    if expected_hash is not None and digest.hexdigest() != expected_hash:
        raise ValueError('复制过程中文件发生变化或校验失败。')
    return {'bytes': destination.stat().st_size, 'sha256': digest.hexdigest()}


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())


def destination_path(destination, excluded):
    target = plain_path(destination)
    if target.exists():
        raise ValueError('目标目录已存在；禁止覆盖，请使用新的目录名。')
    if target == excluded or excluded in target.parents:
        raise ValueError('目标目录不得放在源工作区或源备份内部。')
    if not target.parent.is_dir():
        raise ValueError('目标父目录不存在，请先创建明确的父目录。')
    return target


def check_space(parent, required):
    if required > MAX_TOTAL_BYTES or shutil.disk_usage(parent).free < required + 64 * 2**20:
        raise ValueError('备份超出32GiB上限或目标磁盘空间不足。')


def backup(database, destination):
    database = plain_path(database)
    if not database.is_file():
        raise ValueError('源数据库不存在；不会创建空数据库冒充备份。')
    root = database.parent
    target = destination_path(destination, root)
    staging = None
    # Worker must be stopped. The compute lock also excludes cooperating legacy
    # model operations; web review writes remain allowed through SQLite snapshots.
    with exclusive(root / 'worker.lock'), exclusive(root / 'compute.lock'):
        try:
            check_space(target.parent, database.stat().st_size)
            staging = Path(tempfile.mkdtemp(prefix='.yudun-backup-', dir=target.parent))
            started = time.monotonic()
            def progress(status, remaining, total):
                if time.monotonic() - started > 60 or total * page_size > MAX_DATABASE_BYTES:
                    raise ValueError('数据库备份超时或超过2GiB上限；未发布不完整备份。')
            with closing(readonly(database)) as src, closing(sqlite3.connect(staging / 'review.sqlite3')) as dst:
                src.execute('BEGIN'); src.execute('SELECT COUNT(*) FROM sqlite_master').fetchone()
                page_size = src.execute('PRAGMA page_size').fetchone()[0]
                src.backup(dst, pages=256, progress=progress, sleep=.05)
                # The backup inherits the source's persistent WAL mode. Normalize
                # only this private copy, so validation needs no sidecar files.
                if dst.execute('PRAGMA journal_mode=DELETE').fetchone()[0].lower() != 'delete':
                    raise ValueError('无法将备份副本封装为独立数据库文件。')
            with closing(readonly(staging / 'review.sqlite3')) as db:
                validate_database(db); expected = registered_files(db)
                counts = {name: db.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0] for name in ('datasets', 'records', 'events', 'jobs', 'evaluations')}
                fingerprints = [row[0] for row in db.execute('SELECT DISTINCT code_hash FROM jobs ORDER BY code_hash')]
            required = (staging / 'review.sqlite3').stat().st_size + sum(member(root, name).stat().st_size for name in expected)
            check_space(target.parent, required)
            validate_artifacts(root, expected)
            database_copy = staging / 'review.sqlite3'
            with database_copy.open('rb+') as stream:
                os.fsync(stream.fileno())
            files = {'review.sqlite3': {'bytes': database_copy.stat().st_size, 'sha256': sha_file(database_copy)}}
            for name, digest in expected.items():
                files[name] = copy_checked(member(root, name), staging / name, digest)
            manifest = {'schema_version': 1, 'kind': 'yudun_workspace_backup', 'created': time.time(),
                        'files': files, 'counts': counts, 'job_code_fingerprints': fingerprints,
                        'scope': 'SQLite snapshot and registered score/training artifacts only',
                        'excluded': ['unregistered_orphans', 'model_cache', 'dependencies', 'research_results', 'source_code'],
                        'security': 'plaintext_local_trusted_backup; SHA256 is not a signature'}
            write_json(staging / 'manifest.json', manifest)
            verified = verify(staging)
            if target.exists():
                raise ValueError('目标在备份过程中已被创建，拒绝覆盖。')
            os.rename(staging, target); staging = None
            return {**verified, 'backup_directory': str(target), 'counts': counts}
        finally:
            if staging is not None:
                shutil.rmtree(staging)  # Only this invocation's private staging directory.


def verify(directory, expected_manifest_sha256=None):
    root = plain_path(directory)
    manifest_path = plain_path(root / 'manifest.json')
    if not manifest_path.is_file():
        raise ValueError('备份清单不存在。')
    digest = sha_file(manifest_path)
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError('备份清单与单独记录的SHA-256不匹配。')
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 1 or manifest.get('kind') != 'yudun_workspace_backup':
        raise ValueError('备份清单协议无效。')
    files = manifest.get('files')
    if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES or 'review.sqlite3' not in files:
        raise ValueError('备份成员列表无效。')
    total = 0
    for name, metadata in files.items():
        path = member(root, name)
        if not isinstance(metadata, dict) or type(metadata.get('bytes')) is not int or metadata['bytes'] < 1:
            raise ValueError('备份成员大小无效。')
        total += metadata['bytes']
        if total > MAX_TOTAL_BYTES or (name == 'review.sqlite3' and metadata['bytes'] > MAX_DATABASE_BYTES):
            raise ValueError('备份超过大小上限。')
        if path.stat().st_size != metadata['bytes'] or sha_file(path) != metadata.get('sha256'):
            raise ValueError(f'备份成员校验失败：{name}')
    # An adjacent WAL/journal must not change the meaning of the hashed main DB.
    if any((root / f'review.sqlite3{suffix}').exists() for suffix in ('-wal', '-shm', '-journal')):
        raise ValueError('备份不允许含数据库日志侧文件。')
    with closing(readonly(root / 'review.sqlite3')) as db:
        validate_database(db); expected = registered_files(db)
    if set(files) != {'review.sqlite3', *expected}:
        raise ValueError('备份成员与数据库登记制品不一致。')
    for name, expected_hash in expected.items():
        if files[name]['sha256'] != expected_hash:
            raise ValueError('备份摘要与数据库登记摘要不一致。')
    validate_artifacts(root, expected)
    return {'verified': True, 'manifest_sha256': digest, 'files': len(files), 'bytes': total}


def restore(directory, destination, expected_manifest_sha256=None):
    root = plain_path(directory)
    target = destination_path(destination, root)
    validated = verify(root, expected_manifest_sha256)
    manifest = read_json(root / 'manifest.json')
    check_space(target.parent, validated['bytes'])
    staging = Path(tempfile.mkdtemp(prefix='.yudun-restore-', dir=target.parent))
    try:
        for name, metadata in manifest['files'].items():
            copy_checked(member(root, name), staging / name, metadata['sha256'])
        write_json(staging / 'manifest.json', manifest)
        verify(staging, validated['manifest_sha256'])
        # Verification precedes mutation. Restoration only changes transient job
        # ownership/state in the new DB, never source data or review versions.
        with closing(sqlite3.connect(staging / 'review.sqlite3')) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA trusted_schema=OFF'); db.execute('PRAGMA foreign_keys=ON')
            with db:
                db.execute('BEGIN IMMEDIATE')
                pending = db.execute("SELECT id,status FROM jobs WHERE status IN ('queued','running','cancel_requested')").fetchall()
                now = time.time()
                for item in pending:
                    state = 'cancelled' if item['status'] == 'cancel_requested' else 'interrupted'
                    db.execute('UPDATE jobs SET status=?,stage=?,owner=NULL,heartbeat=NULL,updated=?,error=? WHERE id=?',
                               (state, state, now, '从备份恢复：不会自动重放；请核验输入、代码和设备后显式恢复。', item['id']))
                    detail = canonical({'previous_status': item['status'], 'manifest_sha256': validated['manifest_sha256']})
                    db.execute('INSERT INTO job_events(job_id,created,kind,detail_json) VALUES(?,?,?,?)',
                               (item['id'], now, 'workspace_restored', detail))
                db.execute('DELETE FROM workers')
                # Sessions are transient capabilities, not review evidence. A restored
                # workspace must require fresh sessions while retaining audit events.
                has_sessions = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='review_sessions'").fetchone()
                cleared_sessions = db.execute('DELETE FROM review_sessions').rowcount if has_sessions else 0
            validate_database(db)
        (staging / 'manifest.json').unlink()  # It describes the backup, not the restored/mutated DB.
        record = {**validated, 'restored_at': time.time(), 'jobs_held_or_cancelled': len(pending), 'automatic_replay': False,
                  'review_sessions_cleared': cleared_sessions,
                  'restored_database_sha256': sha_file(staging / 'review.sqlite3')}
        write_json(staging / 'recovery.json', record)
        with (staging / 'review.sqlite3').open('rb+') as stream:
            os.fsync(stream.fileno())
        if target.exists():
            raise ValueError('恢复目标已被创建，拒绝覆盖。')
        os.rename(staging, target); staging = None
        return {**record, 'database': str(target / 'review.sqlite3')}
    finally:
        if staging is not None:
            shutil.rmtree(staging)
