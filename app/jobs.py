"""Durable local screening jobs with transactional fencing and verified checkpoints.

Single host / one workspace, not a distributed queue. Learned-representation
jobs resume optimizer steps; other methods resume complete scores only.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import threading
import traceback
import time
import uuid
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import core
from resource_lock import exclusive, ResourceBusy
from execution_profiles import DEFAULT_PROFILE, resolve_profile

ACTIVE = ('queued', 'running', 'cancel_requested')
TERMINAL = ('succeeded', 'failed', 'conflict', 'cancelled', 'interrupted')
CODE_FILES = ('core.py', 'data_provenance.py', 'jobs.py', 'resource_lock.py', 'frozen_screen.py', 'behavior_screen.py',
              'representation_screen.py', 'neural_screen.py', 'checkpoint_io.py', 'training_runtime.py', 'evaluation_jobs.py', 'execution_profiles.py')


class Cancelled(Exception):
    pass


class Interrupted(Exception):
    pass


def resource_path():
    return core.DATABASE.parent / 'compute.lock'


def fingerprint():
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode()); digest.update((Path(__file__).parent / name).read_bytes())
    for package in ('numpy', 'scipy', 'scikit-learn', 'torch', 'transformers', 'umap-learn', 'safetensors', 'huggingface-hub'):
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = 'not_installed'
        digest.update(f'{package}={installed}'.encode())
    return digest.hexdigest()


def init():
    with core.connect() as db:
        db.executescript('''
          CREATE TABLE IF NOT EXISTS jobs(
            id TEXT PRIMARY KEY, request_key TEXT NOT NULL UNIQUE, payload_hash TEXT NOT NULL,
            dataset TEXT NOT NULL REFERENCES datasets(id), dataset_version INTEGER NOT NULL,
            method TEXT NOT NULL, percentage REAL NOT NULL, code_hash TEXT NOT NULL,
            status TEXT NOT NULL, stage TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
            owner TEXT, created REAL NOT NULL, updated REAL NOT NULL, heartbeat REAL,
            checkpoint_hash TEXT, error TEXT, result_json TEXT);
          CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status,created);
          CREATE UNIQUE INDEX IF NOT EXISTS jobs_one_active_dataset ON jobs(dataset)
            WHERE status IN ('queued','running','cancel_requested');
          CREATE TABLE IF NOT EXISTS job_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL REFERENCES jobs(id),
            created REAL NOT NULL, kind TEXT NOT NULL, detail_json TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS workers(
            id TEXT PRIMARY KEY, heartbeat REAL NOT NULL, started REAL NOT NULL);
          CREATE TABLE IF NOT EXISTS training_snapshots(
            job_id TEXT NOT NULL REFERENCES jobs(id), snapshot_id TEXT NOT NULL,
            step INTEGER NOT NULL, manifest_sha256 TEXT NOT NULL,
            tensor_sha256 TEXT NOT NULL, created REAL NOT NULL,
            PRIMARY KEY(job_id,snapshot_id));
          CREATE TABLE IF NOT EXISTS training_heads(
            job_id TEXT NOT NULL REFERENCES jobs(id), scope TEXT NOT NULL,
            snapshot_id TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
            step INTEGER NOT NULL, total INTEGER NOT NULL,
            PRIMARY KEY(job_id,scope));
          CREATE TABLE IF NOT EXISTS evaluation_inputs(
            job_id TEXT PRIMARY KEY REFERENCES jobs(id), payload_json TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL, original_sha256 TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS evaluation_runs(
            job_id TEXT NOT NULL REFERENCES jobs(id), scope TEXT NOT NULL,
            result_json TEXT NOT NULL, result_sha256 TEXT NOT NULL, created REAL NOT NULL,
            PRIMARY KEY(job_id,scope));
        ''')
        db.execute('BEGIN IMMEDIATE')
        existing = {item['name'] for item in db.execute('PRAGMA table_info(jobs)')}
        for name, definition in (('training_step', 'INTEGER NOT NULL DEFAULT 0'), ('training_total', 'INTEGER'),
                                 ('training_checkpoint_id', 'TEXT'), ('training_checkpoint_hash', 'TEXT'),
                                 ('kind', "TEXT NOT NULL DEFAULT 'screen'"), ('training_scope', "TEXT NOT NULL DEFAULT 'main'"),
                                 ('execution_profile', "TEXT NOT NULL DEFAULT 'reference_fp32'")):
            if name not in existing:
                db.execute(f'ALTER TABLE jobs ADD COLUMN {name} {definition}')
        snapshot_columns = {item['name'] for item in db.execute('PRAGMA table_info(training_snapshots)')}
        if 'scope' not in snapshot_columns:
            db.execute("ALTER TABLE training_snapshots ADD COLUMN scope TEXT NOT NULL DEFAULT 'main'")


def event(db, job_id, kind, detail):
    db.execute('INSERT INTO job_events(job_id,created,kind,detail_json) VALUES(?,?,?,?)',
               (job_id, time.time(), kind, json.dumps(detail, ensure_ascii=False, allow_nan=False)))


def row(db, job_id):
    item = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
    if item is None:
        raise ValueError('任务不存在。')
    return dict(item)


def public(item):
    result = {key: value for key, value in item.items() if key not in {'owner', 'request_key', 'payload_hash', 'result_json'}}
    result['result'] = json.loads(item['result_json']) if item['result_json'] else None
    result['resumable'] = item['status'] in {'failed', 'interrupted'}
    result['checkpoint_scope'] = ('optimizer_steps_and_per_run_results' if item.get('kind') == 'evaluation' else
                                  'optimizer_steps_and_complete_scores' if item['method'].startswith('trained_') else 'score_complete_to_commit')
    return result


def submit(dataset, method, percentage, version, key, *, execution_profile=DEFAULT_PROFILE):
    resolve_profile(execution_profile)
    if execution_profile != DEFAULT_PROFILE and (not isinstance(method, str) or not method.startswith('trained_')):
        raise ValueError('执行配置仅适用于微调模型表示筛查。')
    if not isinstance(key, str) or re.fullmatch(r'[A-Za-z0-9_-]{16,128}', key) is None:
        raise ValueError('需要16—128位字母数字或下划线组成的幂等键。')
    if not isinstance(method, str) or method not in core.SCREEN_METHODS:
        raise ValueError('未知的筛查方法。')
    if type(percentage) not in (int, float) or not math.isfinite(percentage) or not 1 <= percentage <= 50:
        raise ValueError('复核比例须为1—50之间的有限数字。')
    if type(version) is not int or version < 1:
        raise ValueError('数据版本无效。')
    payload_hash = hashlib.sha256(json.dumps([dataset, method, float(percentage), version, execution_profile]).encode()).hexdigest()
    init()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute('SELECT * FROM jobs WHERE request_key=?', (key,)).fetchone()
        if previous:
            if previous['payload_hash'] != payload_hash:
                raise core.VersionConflict('该幂等键已用于不同参数；未创建重复任务。')
            return public(dict(previous)), False
        info = core.dataset_info(db, dataset); core.require_version(info, version)
        if method.startswith(('neural_', 'trained_')) and not 200 <= info['total'] <= 15000:
            raise ValueError('当前神经方法支持200—15000条样本，不会静默抽样。')
        if method.startswith('frozen_') and not 8 <= info['total'] <= 15000:
            raise ValueError('当前固定编码器支持8—15000条样本。')
        if db.execute("SELECT 1 FROM jobs WHERE dataset=? AND status IN ('queued','running','cancel_requested')", (dataset,)).fetchone():
            raise core.VersionConflict('该数据集已有未结束任务。')
        job_id = uuid.uuid4().hex; now = time.time()
        db.execute('''INSERT INTO jobs(id,request_key,payload_hash,dataset,dataset_version,method,percentage,
                    code_hash,status,stage,created,updated) VALUES(?,?,?,?,?,?,?,?,'queued','queued',?,?)''',
                   (job_id, key, payload_hash, dataset, version, method, percentage, fingerprint(), now, now))
        db.execute('UPDATE jobs SET execution_profile=? WHERE id=?', (execution_profile, job_id))
        event(db, job_id, 'submitted', {'dataset_version': version, 'method': method, 'percentage': percentage,
                                     'execution_profile': resolve_profile(execution_profile).manifest()})
        return public(row(db, job_id)), True


def get(job_id):
    init()
    with core.connect() as db:
        result = public(row(db, job_id))
        history = db.execute('SELECT id,created,kind,detail_json FROM job_events WHERE job_id=? ORDER BY id DESC LIMIT 100', (job_id,)).fetchall()
        result['events'] = [{**dict(item), 'detail': json.loads(item['detail_json'])} for item in reversed(history)]
        for item in result['events']:
            item.pop('detail_json')
        return result


def listing(dataset=None):
    init()
    with core.connect() as db:
        if dataset is not None:
            core.dataset_info(db, dataset)
            data = db.execute('SELECT * FROM jobs WHERE dataset=? ORDER BY created DESC LIMIT 20', (dataset,)).fetchall()
        else:
            data = db.execute('SELECT * FROM jobs ORDER BY created DESC LIMIT 20').fetchall()
        last = db.execute('SELECT MAX(heartbeat) FROM workers').fetchone()[0]
        return {'jobs': [public(dict(item)) for item in data], 'worker_online': last is not None and time.time() - last < 15,
                'worker_heartbeat': last, 'scope': 'single_host_single_workspace'}


def cancel(job_id):
    init()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE'); item = row(db, job_id)
        if item['status'] in ('queued', 'running'):
            status = 'cancelled' if item['status'] == 'queued' else 'cancel_requested'
            db.execute('UPDATE jobs SET status=?,updated=? WHERE id=?', (status, time.time(), job_id))
            event(db, job_id, status, {'note': '运行中计算在检查点边界停止，不强杀GPU进程。'})
        return public(row(db, job_id))


def retry(job_id):
    init()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE'); item = row(db, job_id)
        if item['status'] not in ('interrupted', 'failed'):
            raise ValueError('仅失败或中断任务可显式恢复；已完成或取消任务不会重放。')
        core.require_version(core.dataset_info(db, item['dataset']), item['dataset_version'])
        if item['code_hash'] != fingerprint():
            raise core.VersionConflict('代码版本已改变，请创建新任务，不沿用旧检查点。')
        if db.execute("SELECT 1 FROM jobs WHERE dataset=? AND status IN ('queued','running','cancel_requested')", (item['dataset'],)).fetchone():
            raise core.VersionConflict('该数据集已有未结束任务。')
        db.execute("UPDATE jobs SET status='queued',stage='queued',owner=NULL,error=NULL,updated=? WHERE id=?", (time.time(), job_id))
        event(db, job_id, 'retry_requested', {'checkpoint_available': bool(item['checkpoint_hash'] or item['training_checkpoint_id'])})
        return public(row(db, job_id))


class Context:
    def __init__(self, job_id, owner, stop=None, *, scope='main', execution_profile=DEFAULT_PROFILE):
        if re.fullmatch(r'[a-z0-9_]{1,64}', scope) is None:
            raise ValueError('训练子运行编号无效。')
        self.id, self.owner, self.scope = job_id, owner, scope
        self.execution_profile = resolve_profile(execution_profile).name
        self.stop = stop or threading.Event()

    def guard_commit(self, db, *, allow_stop=False):
        item = row(db, self.id)
        if item['owner'] != self.owner or item['status'] not in ('running', 'cancel_requested'):
            raise Cancelled('任务租约不再有效。')
        if item['status'] == 'cancel_requested':
            raise Cancelled('已按请求取消；未提交筛查。')
        if self.stop.is_set() and not allow_stop:
            raise Interrupted('执行器正在安全停机；任务可显式恢复。')
        return item

    def check_running(self):
        with core.connect() as db:
            item = self.guard_commit(db)
            self._check_version(db, item)

    @staticmethod
    def _check_version(db, item):
        current = db.execute('SELECT COALESCE(MAX(id),0) FROM events WHERE dataset=?', (item['dataset'],)).fetchone()[0]
        if current != item['dataset_version']:
            raise core.VersionConflict('运行中数据版本已改变；停止旧计算，不覆盖人工复核。')

    def training_action(self, completed, total):
        with core.connect() as db:
            item = self.guard_commit(db, allow_stop=True)
            self._check_version(db, item)
            if completed % 5 == 0 or completed == total:
                db.execute("UPDATE jobs SET stage='training',training_step=?,training_total=?,training_scope=?,updated=? WHERE id=?",
                           (completed, total, self.scope, time.time(), self.id))
        return 'stop' if self.stop.is_set() else 'continue'

    def interrupt_training(self):
        raise Interrupted('已保存最近完整优化器步，执行器安全停机；请显式恢复。')

    def load_training(self, identity, total):
        from checkpoint_io import read_snapshot
        with core.connect() as db:
            item = self.guard_commit(db)
            self._check_version(db, item)
            head = db.execute('SELECT * FROM training_heads WHERE job_id=? AND scope=?', (self.id, self.scope)).fetchone()
        if item['code_hash'] != fingerprint():
            raise core.VersionConflict('训练代码或依赖版本已改变。')
        identity = {**identity, 'code_hash': item['code_hash'], 'dataset_version': item['dataset_version'], 'training_scope': self.scope}
        saved = None
        legacy_main = self.scope == 'main' and item['training_scope'] == 'main'
        snapshot_id = head['snapshot_id'] if head else item['training_checkpoint_id'] if legacy_main else None
        snapshot_hash = head['manifest_sha256'] if head else item['training_checkpoint_hash'] if legacy_main else None
        if snapshot_id:
            saved = read_snapshot(self.path().parent, snapshot_id, snapshot_hash, identity)
            if saved['updates'] > total:
                raise ValueError('检查点超过当前训练预算。')
        with core.connect() as db:
            db.execute('BEGIN IMMEDIATE'); self.guard_commit(db)
            db.execute('UPDATE jobs SET training_step=?,training_total=?,training_scope=?,training_checkpoint_id=?,training_checkpoint_hash=? WHERE id=?',
                       (saved['updates'] if saved else 0, total, self.scope, snapshot_id, snapshot_hash, self.id))
            event(db, self.id, 'training_restored' if saved else 'training_started',
                  {'step': saved['updates'] if saved else 0, 'total': total, 'scope': self.scope, 'identity': identity})
        self.progress('training', '已校验训练检查点并恢复优化器、采样游标和随机状态。' if saved else '开始可恢复训练；每50步保存一次。')
        return saved

    def save_training(self, identity, state, total):
        from checkpoint_io import write_snapshot, paths
        with core.connect() as db:
            item = self.guard_commit(db, allow_stop=True)
            self._check_version(db, item)
        if item['code_hash'] != fingerprint():
            raise core.VersionConflict('训练代码或依赖版本已改变。')
        identity = {**identity, 'code_hash': item['code_hash'], 'dataset_version': item['dataset_version'], 'training_scope': self.scope}
        snapshot_id = uuid.uuid4().hex
        record = write_snapshot(self.path().parent, snapshot_id, identity, state)
        try:
            with core.connect() as db:
                db.execute('BEGIN IMMEDIATE'); self.guard_commit(db, allow_stop=True)
                self._check_version(db, item)
                db.execute('INSERT INTO training_snapshots(job_id,snapshot_id,step,manifest_sha256,tensor_sha256,created,scope) VALUES(?,?,?,?,?,?,?)',
                           (self.id, snapshot_id, state['updates'], record['manifest_sha256'], record['tensors_sha256'], time.time(), self.scope))
                db.execute('INSERT INTO training_heads VALUES(?,?,?,?,?,?) ON CONFLICT(job_id,scope) DO UPDATE SET snapshot_id=excluded.snapshot_id,manifest_sha256=excluded.manifest_sha256,step=excluded.step,total=excluded.total',
                           (self.id, self.scope, snapshot_id, record['manifest_sha256'], state['updates'], total))
                db.execute('UPDATE jobs SET training_checkpoint_id=?,training_checkpoint_hash=?,training_step=?,training_total=?,training_scope=?,updated=? WHERE id=?',
                           (snapshot_id, record['manifest_sha256'], state['updates'], total, self.scope, time.time(), self.id))
                event(db, self.id, 'training_checkpoint_saved', {'step': state['updates'], 'total': total, 'scope': self.scope, **record})
        except BaseException:
            for path in paths(self.path().parent, snapshot_id):
                path.unlink(missing_ok=True)
            raise
        # Retire DB references first: a crash may leave an unregistered orphan,
        # but must never leave a committed head referencing a deleted file.
        with core.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT snapshot_id FROM training_snapshots WHERE job_id=? AND scope=? ORDER BY created DESC LIMIT -1 OFFSET 2', (self.id, self.scope)).fetchall()
            for entry in old:
                db.execute('DELETE FROM training_snapshots WHERE job_id=? AND snapshot_id=?', (self.id, entry['snapshot_id']))
        for entry in old:
            try:
                for path in paths(self.path().parent, entry['snapshot_id']):
                    path.unlink(missing_ok=True)
            except OSError:
                with core.connect() as db:
                    event(db, self.id, 'checkpoint_cleanup_pending', {'scope': self.scope, 'snapshot_id': entry['snapshot_id']})

    def progress(self, stage, message):
        with core.connect() as db:
            db.execute('BEGIN IMMEDIATE'); self.guard_commit(db)
            db.execute('UPDATE jobs SET stage=?,updated=?,heartbeat=? WHERE id=?', (stage, time.time(), time.time(), self.id))
            event(db, self.id, 'progress', {'stage': stage, 'message': message})

    def path(self):
        # Job identifiers are generated locally, never accepted as filesystem paths.
        if re.fullmatch('[0-9a-f]{32}', self.id) is None:
            raise ValueError('任务编号无效。')
        directory = core.DATABASE.parent / 'jobs' / self.id
        if self.scope != 'main':
            directory = directory / 'runs' / self.scope
        return directory / 'scores.json'

    @staticmethod
    def input_hash(rows):
        return hashlib.sha256(json.dumps([dict(item) for item in rows], ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def load_checkpoint(self, rows):
        with core.connect() as db:
            item = self.guard_commit(db)
        if item['code_hash'] != fingerprint():
            raise core.VersionConflict('执行代码不再匹配提交版本。')
        if not item['checkpoint_hash']:
            self.progress('computing', '正在计算真实模型线索；暂不估计完成百分比。')
            return None
        raw = self.path().read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['checkpoint_hash']:
            raise ValueError('评分检查点校验失败；拒绝使用或静默覆盖。')
        saved = json.loads(raw)
        if saved['input_hash'] != self.input_hash(rows) or saved['code_hash'] != item['code_hash']:
            raise core.VersionConflict('评分检查点不属于当前输入或代码。')
        self.progress('checkpoint_loaded', '已校验并复用完整评分，不重复计算。')
        return saved

    def save_checkpoint(self, rows, scores, reasons, reason, method_metadata):
        with core.connect() as db:
            item = self.guard_commit(db)
        payload = {'input_hash': self.input_hash(rows), 'code_hash': item['code_hash'],
                   'scores': scores.tolist(), 'reasons': reasons, 'reason': reason, 'method_metadata': method_metadata}
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        path = self.path(); path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        with core.connect() as db:
            db.execute('BEGIN IMMEDIATE'); self.guard_commit(db)
            db.execute('UPDATE jobs SET checkpoint_hash=?,updated=? WHERE id=?', (hashlib.sha256(raw).hexdigest(), time.time(), self.id))
            event(db, self.id, 'checkpoint_saved', {'rows': len(rows), 'scope': 'complete_scores'})

    def finish_commit(self, db, result):
        self.guard_commit(db)
        db.execute("UPDATE jobs SET status='succeeded',stage='committed',result_json=?,updated=? WHERE id=?",
                   (json.dumps(result, ensure_ascii=False), time.time(), self.id))
        event(db, self.id, 'succeeded', {'result_version': result['version']})


def interrupt_orphans():
    # Caller MUST own both worker leadership and compute locks; timeouts are insufficient.
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        items = db.execute("SELECT id,status FROM jobs WHERE status IN ('running','cancel_requested')").fetchall()
        for item in items:
            status = 'cancelled' if item['status'] == 'cancel_requested' else 'interrupted'
            db.execute('UPDATE jobs SET status=?,owner=NULL,updated=?,error=? WHERE id=?',
                       (status, time.time(), '前次工作进程已结束；显式恢复后从最近校验通过的训练步或完整评分继续。', item['id']))
            event(db, item['id'], status, {'reason': 'compute_lock_reacquired'})


def claim(owner):
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        item = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
        if item is None:
            return None
        db.execute("UPDATE jobs SET status='running',stage='starting',attempt=attempt+1,owner=?,heartbeat=?,updated=? WHERE id=?",
                   (owner, time.time(), time.time(), item['id']))
        event(db, item['id'], 'claimed', {'owner': owner})
        return row(db, item['id'])


def execute(item, owner, stop=None):
    context = Context(item['id'], owner, stop, execution_profile=item.get('execution_profile', DEFAULT_PROFILE))
    try:
        if item['code_hash'] != fingerprint():
            raise core.VersionConflict('提交后执行代码已改变；请创建新任务。')
        if item.get('kind') == 'evaluation':
            from evaluation_jobs import execute_comparison
            execute_comparison(item, context)
        else:
            core.screen(item['dataset'], item['method'], item['percentage'], item['dataset_version'], task=context)
    except Exception as exc:
        status = 'cancelled' if isinstance(exc, Cancelled) else 'interrupted' if isinstance(exc, Interrupted) else 'conflict' if isinstance(exc, core.VersionConflict) else 'failed'
        with core.connect() as db:
            db.execute('BEGIN IMMEDIATE'); current = row(db, item['id'])
            if current['owner'] == owner and current['status'] in ('running', 'cancel_requested'):
                db.execute('UPDATE jobs SET status=?,stage=?,error=?,updated=? WHERE id=?',
                           (status, status, f'{type(exc).__name__}: {exc}'[:2000], time.time(), item['id']))
                frames = [{'file': Path(frame.filename).name, 'line': frame.lineno, 'function': frame.name}
                          for frame in traceback.extract_tb(exc.__traceback__)[-20:]]
                event(db, item['id'], status, {'exception_type': type(exc).__name__, 'message': str(exc)[:2000],
                                             'stage': current['stage'], 'training_scope': current['training_scope'],
                                             'training_step': current['training_step'], 'frames': frames})


def worker(once=False, stop=None):
    init(); stop = stop or threading.Event(); owner = uuid.uuid4().hex
    # Separate worker leadership from compute ownership: idle workers must not
    # permanently block the legacy evaluation endpoint or a benchmark process.
    with exclusive(core.DATABASE.parent / 'worker.lock'):
        def heartbeat():
            while not stop.is_set():
                try:
                    with core.connect() as db:
                        now = time.time()
                        db.execute('INSERT INTO workers(id,heartbeat,started) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET heartbeat=excluded.heartbeat', (owner, now, now))
                        db.execute("UPDATE jobs SET heartbeat=? WHERE owner=? AND status IN ('running','cancel_requested')", (now, owner))
                except Exception:
                    # A temporary database lock must not terminate model training.
                    pass
                stop.wait(2)
        thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
        try:
            recovered = False
            while not stop.is_set():
                item = None
                try:
                    with exclusive(resource_path()):
                        if not recovered:
                            interrupt_orphans(); recovered = True
                        item = claim(owner)
                        if item is not None:
                            execute(item, owner, stop)
                except ResourceBusy:
                    if once:
                        raise
                if once:
                    break
                if item is None:
                    stop.wait(1)
        finally:
            stop.set(); thread.join(timeout=35)
            with core.connect() as db:
                db.execute('DELETE FROM workers WHERE id=?', (owner,))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=core.DATABASE)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(); core.DATABASE = args.database.resolve()
    if not core.DATABASE.is_file():
        parser.error('数据库不存在；请先显式初始化工作区，确认与服务使用同一--database。')
    import signal
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        worker(args.once, stop=stop)
    except ResourceBusy as exc:
        print(str(exc), flush=True)
        raise SystemExit(2)
