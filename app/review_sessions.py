"""Optional, locally recorded review sessions; declarations are not identity proof."""
import hashlib
import json
import re
import secrets
import time

import core

LIFETIME_SECONDS = 30 * 60
REASONS = {'normal_context', 'label_conflict', 'suspicious_structure', 'uncertain', 'other'}


def now():
    return time.time()


def ensure_schema(db):
    db.execute('''CREATE TABLE IF NOT EXISTS review_sessions(
        token_hash TEXT PRIMARY KEY, dataset TEXT NOT NULL, row_id INTEGER NOT NULL,
        version INTEGER NOT NULL, started REAL NOT NULL, expires REAL NOT NULL,
        payload_hash TEXT, result_json TEXT,
        FOREIGN KEY(dataset,row_id) REFERENCES records(dataset,row_id) ON DELETE CASCADE)''')


def start(dataset, row_id, version):
    token = secrets.token_urlsafe(32)
    stamp = now()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        ensure_schema(db)
        core.require_version(core.dataset_info(db, dataset), version)
        row = db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (dataset, row_id)).fetchone()
        if row is None or row['status'] != 'quarantined':
            raise ValueError('仅能复核当前隔离中的样本，请刷新后重试。')
        db.execute('INSERT INTO review_sessions(token_hash,dataset,row_id,version,started,expires) VALUES(?,?,?,?,?,?)',
                   (hashlib.sha256(token.encode('ascii')).hexdigest(), dataset, row_id, version, stamp, stamp + LIFETIME_SECONDS))
    return {'token': token, 'version': version, 'expires_in_seconds': LIFETIME_SECONDS}


def finish(dataset, row_id, payload, version):
    token = payload.get('token')
    target = payload.get('status')
    reason = payload.get('reason_code')
    note = payload.get('note')
    reviewer = payload.get('reviewer')
    actor = payload.get('actor_declaration')
    elapsed = payload.get('active_ms')
    if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]{43}', token):
        raise ValueError('复核会话无效，请重新开始。')
    if target not in ('quarantined', 'restored') or not isinstance(reason, str) or reason not in REASONS:
        raise ValueError('复核决定或原因无效。')
    if not isinstance(note, str) or not (1 <= len(note.strip()) <= 500):
        raise ValueError('请填写 1 至 500 字的复核说明。')
    if not isinstance(reviewer, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', reviewer):
        raise ValueError('复核代号须为 1 至 32 位字母、数字、下划线或连字符。')
    if actor not in ('declared_human', 'automated'):
        raise ValueError('请声明人工复核或自动化测试；声明不构成身份验证。')
    if type(elapsed) is not int or elapsed < 0:
        raise ValueError('复核计时无效。')
    decision = {'status': target, 'reason_code': reason, 'note': note.strip(), 'reviewer': reviewer,
                'actor_declaration': actor, 'active_ms': elapsed, 'version': version}
    digest = hashlib.sha256(json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    token_hash = hashlib.sha256(token.encode('ascii')).hexdigest()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        ensure_schema(db)
        session = db.execute('SELECT * FROM review_sessions WHERE token_hash=?', (token_hash,)).fetchone()
        if session is None or session['dataset'] != dataset or session['row_id'] != row_id:
            raise ValueError('复核会话与样本不匹配，请重新开始。')
        if session['payload_hash']:
            if not secrets.compare_digest(session['payload_hash'], digest):
                raise core.VersionConflict('复核会话已经提交，不能用于不同决定。')
            return json.loads(session['result_json'])
        stamp = now()
        if stamp < session['started'] or stamp > session['expires']:
            raise ValueError('复核会话已过期或系统时间发生变化，请重新开始。')
        if elapsed > int((stamp - session['started']) * 1000):
            raise ValueError('活动计时超过会话经过时间，请重新开始。')
        if version != session['version']:
            raise core.VersionConflict('复核使用的数据版本已变化，请重新开始。')
        core.require_version(core.dataset_info(db, dataset), session['version'])
        row = db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (dataset, row_id)).fetchone()
        if row is None or row['status'] != 'quarantined':
            raise core.VersionConflict('样本状态已变化，请重新开始。')
        if target == 'restored':
            db.execute('UPDATE records SET status=? WHERE dataset=? AND row_id=?', (target, dataset, row_id))
        detail = {**decision, 'mode': 'audited_review_v1', 'started_at': session['started'],
                  'finished_at': stamp, 'wall_ms': int((stamp - session['started']) * 1000),
                  'timing_note': '客户端活动时间自报；人工身份和实际注意力未经验证'}
        event_id = core.record_event(db, dataset, 'review' if target == 'restored' else 'confirm_quarantine',
                                     row_id=row_id, previous='quarantined', current=target, detail=detail)
        result = {'ok': True, 'event_id': event_id, 'version': event_id, 'status': target}
        db.execute('UPDATE review_sessions SET payload_hash=?,result_json=? WHERE token_hash=?',
                   (digest, json.dumps(result, ensure_ascii=False), token_hash))
    return result
