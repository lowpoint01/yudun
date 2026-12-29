"""Apply sealed review decisions to the original unchanged workspace snapshot.

The source export, private seal, queue and result must each match an externally
saved SHA-256. Skips and unfinished rows are left untouched. A single SQLite
transaction checks the source version and audit head before applying decisions.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import blind_review as blind
import core


def pinned(path, digest, limit):
    path = Path(path)
    if not re.fullmatch(r'[0-9a-f]{64}', digest) or path.stat().st_size > limit:
        raise ValueError('文件大小或摘要无效。')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('文件与外部摘要不一致。')
    return raw


def validate_materials(source, source_sha, queue, queue_sha, seal, seal_sha, results, results_sha):
    raw_source = pinned(source, source_sha, blind.MAX_EXPORT)
    manifest, source_rows = blind.bounded_zip(raw_source, source_sha)
    with zipfile.ZipFile(io.BytesIO(raw_source)) as archive:
        retained_rows = [json.loads(line) for line in archive.read('retained.jsonl').splitlines()]
    source_snapshot = source_rows + retained_rows
    if (any(type(row.get('row_id')) is not int for row in source_snapshot)
            or len({row['row_id'] for row in source_snapshot}) != len(source_snapshot)):
        raise ValueError('源数据分区编号无效。')
    queue_doc = blind.load_queue(queue, queue_sha)
    seal_doc = json.loads(pinned(seal, seal_sha, blind.MAX_MEMBER))
    report = json.loads(pinned(results, results_sha, blind.MAX_MEMBER))
    items, mapping = queue_doc['items'], seal_doc.get('source_map')
    if (seal_doc.get('schema') != 'yudun.blind-seal.v1' or seal_doc.get('queue_sha256') != queue_sha
            or seal_doc.get('source_export_sha256') != source_sha or seal_doc.get('count') != len(items)
            or seal_doc.get('dataset') != manifest['dataset']['id']
            or seal_doc.get('dataset_version') != manifest['dataset']['version']
            or seal_doc.get('audit_head') != manifest['audit_chain']['head']
            or not isinstance(mapping, dict) or set(mapping) != {x['id'] for x in items}
            or any(type(x) is not int or x <= 0 for x in mapping.values()) or len(set(mapping.values())) != len(mapping)):
        raise ValueError('封存材料与源导出或队列不一致。')
    if (any(type(row.get('row_id')) is not int or row.get('status') != 'quarantined'
            or row.get('review_decision_recorded') is not False or type(row.get('score')) not in (int, float)
            for row in source_rows) or len({row['row_id'] for row in source_rows}) != len(source_rows)):
        raise ValueError('源隔离队列无效。')
    source_rows.sort(key=lambda row: (-row['score'], row['row_id']))
    if len(source_rows) < len(items):
        raise ValueError('源队列不足。')
    for item, source_row in zip(items, source_rows):
        if (mapping[item['id']] != source_row['row_id'] or item['text'] != source_row['text']
                or item['label'] != source_row['label'] or item['score'] != source_row['score']
                or item['reason'] != source_row.get('reason')):
            raise ValueError('队列内容或排序与源数据不一致。')
    if (report.get('schema') != 'yudun.blind-results.v1' or report.get('queue_sha256') != queue_sha
            or report.get('total') != len(items) or not isinstance(report.get('events'), list)
            or report.get('completed') != len(report['events']) or len(report['events']) > len(items)):
        raise ValueError('结果与封存队列不一致。')
    previous, selected, requests = '0' * 64, [], set()
    for position, event in enumerate(report['events']):
        if not isinstance(event, dict) or set(event) != {'position', 'item_id', 'request_id', 'payload', 'started', 'finished', 'prev_hash', 'hash'}:
            raise ValueError('结果事件格式无效。')
        payload = event['payload']
        if (event['position'] != position or event['item_id'] != items[position]['id'] or event['prev_hash'] != previous
                or not isinstance(event['request_id'], str) or not re.fullmatch(r'[0-9a-f]{32}', event['request_id'])
                or not isinstance(payload, dict) or set(payload) != {'decision', 'reason', 'note', 'reviewer', 'actor', 'active_ms'}
                or payload['decision'] not in ('restore', 'quarantine', 'skip')
                or not isinstance(payload['reason'], str) or payload['reason'] not in blind.REASONS
                or not isinstance(payload['note'], str) or not 1 <= len(payload['note'].strip()) <= 500
                or not isinstance(payload['reviewer'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', payload['reviewer'])
                or payload['actor'] not in ('declared_human', 'automated')
                or type(payload['active_ms']) is not int or payload['active_ms'] < 0
                or type(event['started']) not in (int, float) or type(event['finished']) not in (int, float)
                or not 0 <= event['finished'] - event['started'] <= 1800
                or payload['active_ms'] > int((event['finished'] - event['started']) * 1000)):
            raise ValueError('复核事件内容或顺序无效。')
        digest = blind.event_hash(position, event['item_id'], event['request_id'], payload, event['started'], event['finished'], previous)
        if event['hash'] != digest:
            raise ValueError('复核结果链摘要不匹配。')
        if event['request_id'] in requests:
            raise ValueError('复核结果存在重复请求编号。')
        requests.add(event['request_id'])
        previous = digest
        if payload['decision'] != 'skip':
            selected.append((mapping[event['item_id']], event))
    return {'seal': seal_doc, 'report': report, 'items': items, 'selected': selected,
            'source_snapshot': source_snapshot}


def apply(database, source, source_sha, queue, queue_sha, seal, seal_sha, results, results_sha, expected_dataset=None):
    verified = validate_materials(source, source_sha, queue, queue_sha, seal, seal_sha, results, results_sha)
    seal_doc, report, items, selected = (verified['seal'], verified['report'], verified['items'], verified['selected'])
    if expected_dataset is not None and seal_doc['dataset'] != expected_dataset:
        raise ValueError('组织者包不属于当前数据集。')
    if len(report['events']) != len(items):
        raise ValueError('队列尚未结束；请完成全部条目或明确跳过后再应用。')
    if not selected:
        raise ValueError('没有可应用的复核决定，跳过和未处理不能当作决定。')
    database = Path(database).resolve()
    if not database.is_file():
        raise ValueError('工作区不存在。')
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as probe:
        columns = {row[1] for row in probe.execute('PRAGMA table_info(events)')}
        if not {'prev_hash', 'hash'} <= columns:
            raise ValueError('工作区尚无完整审计链；请先按原有流程迁移并封存。')
    with core.connect(database) as db:
        db.execute('BEGIN IMMEDIATE')
        info = core.dataset_info(db, seal_doc['dataset'])
        core.require_version(info, seal_doc['dataset_version'])
        chain = core.verify_audit_chain(db, seal_doc['dataset'])
        if not chain['valid'] or chain['head'] != seal_doc['audit_head']:
            raise ValueError('源数据审计链已变化；未应用决定。')
        core.dataset_provenance(db, seal_doc['dataset'], verify=True)
        keys = ('row_id', 'text', 'label', 'status', 'score', 'reason')
        current = db.execute('SELECT row_id,text,label,status,score,reason FROM records WHERE dataset=? ORDER BY row_id',
                             (seal_doc['dataset'],)).fetchall()
        expected = sorted(verified['source_snapshot'], key=lambda row: row['row_id'])
        if len(current) != len(expected) or any(any(row[key] != old.get(key) for key in keys)
                                                for row, old in zip(current, expected)):
            raise core.VersionConflict('源样本或状态与封存快照不同；未应用决定。')
        for row_id, event in selected:
            row = db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (seal_doc['dataset'], row_id)).fetchone()
            if row is None or row['status'] != 'quarantined':
                raise core.VersionConflict('样本状态已变化；未应用决定。')
            payload = event['payload']
            target = 'restored' if payload['decision'] == 'restore' else 'quarantined'
            if target == 'restored':
                db.execute('UPDATE records SET status=? WHERE dataset=? AND row_id=?', (target, seal_doc['dataset'], row_id))
            detail = {'mode': 'audited_review_v1', 'status': target, 'reason_code': payload['reason'],
                      'note': payload['note'], 'reviewer': payload['reviewer'], 'actor_declaration': payload['actor'],
                      'active_ms': payload['active_ms'], 'version': seal_doc['dataset_version'],
                      'started_at': event['started'], 'finished_at': event['finished'],
                      'wall_ms': int((event['finished'] - event['started']) * 1000),
                      'timing_note': '客户端活动时间自报；人工身份和实际注意力未经验证',
                      'blind_queue_sha256': queue_sha, 'blind_results_sha256': results_sha,
                      'blind_event_hash': event['hash'], 'blind_position': event['position']}
            core.record_event(db, seal_doc['dataset'], 'review' if target == 'restored' else 'confirm_quarantine',
                              row_id=row_id, previous='quarantined', current=target, detail=detail)
    return {'applied': len(selected), 'skipped': len(report['events']) - len(selected),
            'unfinished': len(items) - len(report['events']), 'queue_sha256': queue_sha,
            'results_sha256': results_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('database', 'source', 'queue', 'seal', 'results'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('source-sha', 'queue-sha', 'seal-sha', 'results-sha'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(json.dumps(apply(args.database, args.source, args.source_sha, args.queue, args.queue_sha,
                           args.seal, args.seal_sha, args.results, args.results_sha), ensure_ascii=False))


if __name__ == '__main__':
    main()
