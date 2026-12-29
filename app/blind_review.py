"""Prepare and run a local, isolated review queue from a sealed v4 export.

This controls the served interface, not the reviewer's access to the computer.
Review declarations and elapsed time are self-reported, not authentication.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import secrets
import sqlite3
import time
import uuid
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, jsonify, render_template, request

MAX_EXPORT = 80 * 1024 * 1024
MAX_MEMBER = 40 * 1024 * 1024
REASONS = {'normal_context', 'label_conflict', 'suspicious_structure', 'uncertain', 'other'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded_zip(raw, expected):
    if len(raw) > MAX_EXPORT or not re.fullmatch(r'[0-9a-f]{64}', expected) or sha(raw) != expected:
        raise ValueError('导出文件大小或外部摘要不符。')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        if (len(names) != len(set(names)) or len(names) > 20 or 'manifest.json' not in names
                or any(item.file_size > MAX_MEMBER or item.is_dir() for item in members)
                or sum(item.file_size for item in members) > MAX_EXPORT):
            raise ValueError('导出成员重复或超出限制。')
        manifest = json.loads(archive.read('manifest.json'))
        entries = manifest.get('files')
        if manifest.get('schema_version') != 4 or not isinstance(entries, dict) or set(names) != set(entries) | {'manifest.json'}:
            raise ValueError('需要完整的 v4 导出。')
        for name, meta in entries.items():
            content = archive.read(name)
            if len(content) != meta.get('bytes') or sha(content) != meta.get('sha256'):
                raise ValueError('导出成员校验失败。')
        if not manifest.get('audit_chain', {}).get('valid'):
            raise ValueError('导出未记录有效审计链。')
        rows = [json.loads(line) for line in archive.read('quarantined.jsonl').splitlines()]
    return manifest, rows


def prepare(source, expected, public_dir, private_dir, count=40):
    public_dir, private_dir = Path(public_dir).resolve(), Path(private_dir).resolve()
    if (public_dir == private_dir or public_dir.is_relative_to(private_dir) or private_dir.is_relative_to(public_dir)
            or public_dir.exists() or private_dir.exists()):
        raise ValueError('公开和私有目录必须是两个互不包含的新目录。')
    if type(count) is not int or not 1 <= count <= 500:
        raise ValueError('队列数量须为 1—500。')
    source = Path(source)
    if source.stat().st_size > MAX_EXPORT:
        raise ValueError('导出文件过大。')
    manifest, rows = bounded_zip(source.read_bytes(), expected)
    ids = set()
    for row in rows:
        row_id, score = row.get('row_id'), row.get('score')
        if (type(row_id) is not int or row_id <= 0 or row_id in ids or row.get('status') != 'quarantined'
                or type(row.get('label')) is not int or row['label'] not in (0, 1)
                or not isinstance(row.get('text'), str) or not 0 < len(row['text']) <= 16000
                or type(score) not in (int, float) or not math.isfinite(score)
                or row.get('review_decision_recorded') is not False
                or (row.get('reason') is not None and not isinstance(row['reason'], str))):
            raise ValueError('隔离队列含无效、重复、已复核或无分数的样本。')
        ids.add(row_id)
    if len(rows) < count:
        raise ValueError('待复核隔离样本不足，未创建队列。')
    rows.sort(key=lambda r: (-r['score'], r['row_id']))
    selected = rows[:count]
    # Identifiers carry no source row number or experimental condition.
    items, mapping = [], {}
    for row in selected:
        key = uuid.uuid4().hex
        items.append({'id': key, 'text': row['text'], 'label': row['label'],
                      'score': row['score'], 'reason': row.get('reason')})
        mapping[key] = row['row_id']
    queue = {'schema': 'yudun.blind-queue.v1', 'items': items}
    queue_bytes = canonical(queue)
    seal = {'schema': 'yudun.blind-seal.v1', 'queue_sha256': sha(queue_bytes), 'count': count,
            'source_export_sha256': expected, 'dataset': manifest['dataset']['id'],
            'dataset_version': manifest['dataset']['version'], 'audit_head': manifest['audit_chain']['head'],
            'source_map': mapping, 'selection': 'score_desc_row_id_asc',
            'limitations': ['身份与注意力未认证', '界面隔离不阻止访问本机其他文件', '已见数据不能称为独立验证']}
    # Separate directories are required: the reviewer receives only queue.json.
    public_dir.mkdir(parents=False, exist_ok=False)
    private_dir.mkdir(parents=False, exist_ok=False)
    (public_dir / 'queue.json').write_bytes(queue_bytes)
    (private_dir / 'seal.json').write_bytes(canonical(seal))
    return {'queue_sha256': seal['queue_sha256'], 'seal_sha256': sha(canonical(seal)), 'count': count}


def load_queue(path, expected):
    path = Path(path)
    if path.stat().st_size > MAX_MEMBER:
        raise ValueError('队列文件过大。')
    raw = path.read_bytes()
    if not re.fullmatch(r'[0-9a-f]{64}', expected) or not secrets.compare_digest(sha(raw), expected):
        raise ValueError('队列摘要与外部锚点不符。')
    queue = json.loads(raw)
    items = queue.get('items')
    if (queue.get('schema') != 'yudun.blind-queue.v1' or not isinstance(items, list)
            or not 1 <= len(items) <= 500):
        raise ValueError('队列格式无效。')
    keys = set()
    for item in items:
        if (not isinstance(item, dict) or set(item) != {'id', 'text', 'label', 'score', 'reason'}
                or not isinstance(item['id'], str) or not re.fullmatch(r'[0-9a-f]{32}', item['id'])
                or item['id'] in keys or not isinstance(item['text'], str) or not 0 < len(item['text']) <= 16000
                or type(item['label']) is not int or item['label'] not in (0, 1)
                or type(item['score']) not in (int, float) or not math.isfinite(item['score'])
                or (item['reason'] is not None and not isinstance(item['reason'], str))):
            raise ValueError('队列成员无效。')
        keys.add(item['id'])
    return queue


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def db_connect(path, queue_hash):
    db = sqlite3.connect(path, timeout=30, factory=ClosingConnection)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    db.execute('''CREATE TABLE IF NOT EXISTS decisions (
        position INTEGER PRIMARY KEY, item_id TEXT NOT NULL UNIQUE, request_id TEXT NOT NULL UNIQUE,
        payload_json TEXT NOT NULL, started REAL NOT NULL, finished REAL NOT NULL,
        prev_hash TEXT NOT NULL, hash TEXT NOT NULL)''')
    db.execute('INSERT OR IGNORE INTO metadata(key,value) VALUES(?,?)', ('queue_sha256', queue_hash))
    if db.execute('SELECT value FROM metadata WHERE key=?', ('queue_sha256',)).fetchone()[0] != queue_hash:
        db.close()
        raise ValueError('记录数据库属于另一批队列。')
    db.commit()
    return db


def event_hash(position, item_id, request_id, payload, started, finished, previous):
    return sha(canonical({'position': position, 'item_id': item_id, 'request_id': request_id,
                          'payload': payload, 'started': started, 'finished': finished, 'prev_hash': previous}))


def verified_events(db, items):
    records = db.execute('SELECT * FROM decisions ORDER BY position').fetchall()
    previous = '0' * 64
    output = []
    for position, row in enumerate(records):
        if position >= len(items) or row['position'] != position or row['item_id'] != items[position]['id'] or row['prev_hash'] != previous:
            raise ValueError('复核记录顺序或链不一致。')
        payload = json.loads(row['payload_json'])
        digest = event_hash(position, row['item_id'], row['request_id'], payload, row['started'], row['finished'], previous)
        if not secrets.compare_digest(digest, row['hash']):
            raise ValueError('复核记录摘要不一致。')
        output.append({'position': position, 'item_id': row['item_id'], 'request_id': row['request_id'],
                       'payload': payload, 'started': row['started'], 'finished': row['finished'],
                       'prev_hash': previous, 'hash': digest})
        previous = digest
    return output


def make_app(queue_path, expected, database):
    queue = load_queue(queue_path, expected)
    items = queue['items']
    database = Path(database).resolve()
    if not database.parent.is_dir():
        raise ValueError('复核记录的父目录不存在。')
    with db_connect(database, expected) as db:
        verified_events(db, items)
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 8192
    token = secrets.token_urlsafe(32)
    # Active sessions are deliberately transient and expire on restart.
    sessions = {}

    @app.before_request
    def protect():
        if request.host.split(':', 1)[0].lower() not in ('127.0.0.1', 'localhost'):
            return jsonify(error='仅允许本机访问。'), 403
        if request.method == 'POST':
            origin = request.headers.get('Origin')
            if origin and urlparse(origin).netloc != request.host:
                return jsonify(error='来源不匹配。'), 403
            if not secrets.compare_digest(request.headers.get('X-Local-Token', '').encode(), token.encode()):
                return jsonify(error='会话无效，请刷新。'), 403

    @app.after_request
    def headers(response):
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'no-referrer'
        return response

    @app.errorhandler(ValueError)
    def bad(exc):
        return jsonify(error=str(exc)), 400

    @app.get('/')
    def home():
        return render_template('blind_review.html', token=token)

    @app.post('/api/current')
    def current():
        with db_connect(database, expected) as db:
            events = verified_events(db, items)
        position = len(events)
        if position == len(items):
            return jsonify(complete=True, completed=position, total=len(items))
        session = secrets.token_urlsafe(32)
        sessions.clear()
        sessions[session] = (position, time.time())
        return jsonify(complete=False, completed=position, total=len(items), item=items[position], session=session)

    @app.post('/api/decision')
    def decide():
        value = request.get_json(silent=True)
        if not isinstance(value, dict) or set(value) != {'session', 'request_id', 'decision', 'reason', 'note', 'reviewer', 'actor', 'active_ms'}:
            raise ValueError('请求格式无效。')
        session, request_id = value['session'], value['request_id']
        if not isinstance(session, str) or not isinstance(request_id, str) or not re.fullmatch(r'[0-9a-f]{32}', request_id):
            raise ValueError('复核会话或请求编号无效。')
        if (value['decision'] not in ('restore', 'quarantine', 'skip') or not isinstance(value['reason'], str) or value['reason'] not in REASONS
                or not isinstance(value['note'], str) or not 1 <= len(value['note'].strip()) <= 500
                or not isinstance(value['reviewer'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', value['reviewer'])
                or value['actor'] not in ('declared_human', 'automated')
                or type(value['active_ms']) is not int or value['active_ms'] < 0):
            raise ValueError('复核决定、原因、声明或计时无效。')
        payload = {k: value[k] for k in ('decision', 'reason', 'note', 'reviewer', 'actor', 'active_ms')}
        payload['note'] = payload['note'].strip()
        with db_connect(database, expected) as db:
            db.execute('BEGIN IMMEDIATE')
            events = verified_events(db, items)
            existing = db.execute('SELECT * FROM decisions WHERE request_id=?', (request_id,)).fetchone()
            if existing:
                if json.loads(existing['payload_json']) != payload:
                    return jsonify(error='该请求编号已经用于不同决定。'), 409
                return jsonify(ok=True, position=existing['position'], replay=True)
            if session not in sessions:
                return jsonify(error='复核会话已过期，请刷新。'), 409
            position, started = sessions[session]
            finished = time.time()
            if (position != len(events) or finished < started or finished - started > 1800
                    or value['active_ms'] > int((finished - started) * 1000)):
                return jsonify(error='队列已变化或会话计时无效，请刷新。'), 409
            previous = events[-1]['hash'] if events else '0' * 64
            digest = event_hash(position, items[position]['id'], request_id, payload, started, finished, previous)
            db.execute('INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?)',
                       (position, items[position]['id'], request_id, canonical(payload).decode('utf-8'), started, finished, previous, digest))
        sessions.pop(session, None)
        return jsonify(ok=True, position=position, replay=False)

    @app.get('/api/results')
    def results():
        with db_connect(database, expected) as db:
            events = verified_events(db, items)
        return jsonify(schema='yudun.blind-results.v1', queue_sha256=expected, total=len(items),
                       completed=len(events), events=events,
                       note='人工与自动化为自报；计时和身份未验证。未处理和跳过不等于恢复或继续隔离。')

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--export', type=Path, required=True)
    prep.add_argument('--sha256', required=True)
    prep.add_argument('--review-dir', type=Path, required=True)
    prep.add_argument('--private-dir', type=Path, required=True)
    prep.add_argument('--count', type=int, default=40)
    serve = sub.add_parser('serve')
    serve.add_argument('--queue', type=Path, required=True)
    serve.add_argument('--sha256', required=True)
    serve.add_argument('--database', type=Path, required=True)
    serve.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.export, args.sha256, args.review_dir, args.private_dir, args.count), ensure_ascii=False))
    else:
        if not 1 <= args.port <= 65535:
            parser.error('端口无效。')
        from waitress import serve as run
        from resource_lock import exclusive
        with exclusive(args.database.resolve().parent / 'blind-review.lock'):
            app = make_app(args.queue, args.sha256, args.database)
            print(f'复核服务：http://127.0.0.1:{args.port}', flush=True)
            run(app, host='127.0.0.1', port=args.port, threads=1, max_request_body_size=8192)


if __name__ == '__main__':
    main()
