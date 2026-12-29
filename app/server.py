"""Local-only experimental text data review service."""
import io
import importlib.util
import json
import os
import re
import secrets
import threading
import tempfile
import time
import uuid
import hashlib
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, g, jsonify, render_template, request, send_file

import core
import jobs
import review_sessions
from resource_lock import exclusive, ResourceBusy

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
TOKEN = secrets.token_urlsafe(32)
SCREEN_LOCK = threading.Lock()
REQUEST_ID = re.compile(r'[A-Za-z0-9_-]{8,64}')


class BadContentType(ValueError):
    """A JSON API received a non-JSON body."""


@app.before_request
def observe_request():
    supplied = request.headers.get('X-Request-ID', '')
    g.request_id = supplied if REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
    g.started = time.monotonic()
    if request.endpoint == 'fixed_review_apply':
        request.max_content_length = 96 * 1024 * 1024


@app.before_request
def protect_local():
    host = request.host.split(':', 1)[0].lower()
    if host not in {'127.0.0.1', 'localhost'}:
        return jsonify(error='仅支持本机访问。'), 403
    if request.method == 'POST':
        origin = request.headers.get('Origin')
        if origin and urlparse(origin).netloc != request.host:
            return jsonify(error='请求来源不匹配。'), 403
        if not secrets.compare_digest(request.headers.get('X-Local-Token', '').encode('utf-8'), TOKEN.encode('ascii')):
            return jsonify(error='本地会话已过期，请刷新。'), 403


@app.after_request
def headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=(), payment=(), usb=()'
    response.headers['Cross-Origin-Opener-Policy'] = 'same-origin'
    response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
    response.headers['X-Request-ID'] = g.get('request_id', '')
    response.headers['Server'] = 'yudun-local'
    if request.path.startswith('/api/'):
        app.logger.info('%s', json.dumps({
            'request_id': g.get('request_id', ''), 'method': request.method,
            'path': request.path, 'status': response.status_code,
            'duration_ms': round((time.monotonic() - g.get('started', time.monotonic())) * 1000, 1),
        }, ensure_ascii=False, sort_keys=True))
    return response


@app.errorhandler(ValueError)
def invalid(exc):
    return jsonify(error=str(exc), request_id=g.get('request_id')), 400


@app.errorhandler(BadContentType)
def bad_content_type(exc):
    return jsonify(error=str(exc), request_id=g.get('request_id')), 415


@app.errorhandler(404)
def not_found(_):
    return jsonify(error='资源不存在。', request_id=g.get('request_id')), 404


@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify(error='请求方法不受支持。', request_id=g.get('request_id')), 405


@app.errorhandler(500)
def internal_error(_):
    app.logger.exception('未处理的服务端错误 request_id=%s', g.get('request_id', ''))
    return jsonify(error='服务端内部错误；请查看本机日志。', request_id=g.get('request_id')), 500


@app.errorhandler(core.VersionConflict)
def conflict(exc):
    return jsonify(error=str(exc), request_id=g.get('request_id')), 409


def json_object() -> dict:
    if not request.is_json:
        if not request.content_type and not request.get_data(cache=True):
            raise ValueError('请求体必须是 JSON 对象。')
        raise BadContentType('请求体必须使用 application/json。')
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValueError('请求体必须是 JSON 对象。')
    return payload


def expected_version(value) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError('缺少有效的数据版本，请刷新页面后重试。')
    return value


@app.errorhandler(ResourceBusy)
def resource_busy(exc):
    return jsonify(error=str(exc)), 409


@app.errorhandler(413)
def oversized(_):
    return jsonify(error='请求文件过大，请检查所选文件和大小限制。'), 413


@app.get('/')
def home():
    return render_template('index.html', token=TOKEN)


@app.get('/api/datasets')
def list_datasets():
    with core.connect() as db:
        db.execute('BEGIN')
        ids = db.execute('SELECT id FROM datasets ORDER BY created DESC LIMIT 50').fetchall()
        return jsonify([core.dataset_info(db, row['id']) for row in ids])


@app.post('/api/datasets')
def upload():
    file = request.files.get('file')
    if not file or not file.filename or not file.filename.lower().endswith(('.csv', '.jsonl')):
        raise ValueError('请选择 CSV 或 JSONL 文件。')
    metadata = {key: request.form[key] for key in core.provenance.CARD_LIMITS if key in request.form}
    dataset = core.create_dataset(Path(file.filename).name, file.read(), metadata)
    return jsonify(id=dataset)


@app.post('/api/demo')
def demo():
    dataset = core.create_dataset('本地虚构示例.csv', core.demo_csv(),
        {'source': '项目内生成的本地虚构演示样本，不是防护效果验证数据。',
         'label0': '正常内容（演示标签，非人工标注研究真值）',
         'label1': '潜在提示注入（演示标签，非人工标注研究真值）'})
    return jsonify(id=dataset)


@app.get('/api/datasets/<dataset>')
def get_dataset(dataset):
    with core.connect() as db:
        db.execute('BEGIN')
        return jsonify(core.dataset_info(db, dataset))


@app.get('/api/datasets/<dataset>/provenance')
def get_provenance(dataset):
    with core.connect() as db:
        db.execute('BEGIN')
        return jsonify(core.dataset_provenance(db, dataset, verify=True))


@app.get('/api/datasets/<dataset>/audit')
def audit_chain(dataset):
    """Return the append-only event chain and a fresh tamper check."""
    with core.connect() as db:
        db.execute('BEGIN')
        core.dataset_info(db, dataset)
        chain = core.verify_audit_chain(db, dataset)
        rows = db.execute('''SELECT e.id,e.row_id,e.action,e.previous,e.current,e.created,
                e.prev_hash,e.hash,d.detail_json
            FROM events e LEFT JOIN event_details d ON d.event_id=e.id
            WHERE e.dataset=? ORDER BY e.id LIMIT 10000''', (dataset,)).fetchall()
    events = []
    for row in rows:
        item = dict(row)
        detail = item.pop('detail_json')
        item['detail'] = json.loads(detail) if detail else None
        events.append(item)
    payload = {'dataset': dataset, **chain, 'events': events,
               'truncated': len(events) == 10000,
               'note': '链内篡改可检测；整库重写或截断需要外部锚点，当前未提供。'}
    return jsonify(payload), (200 if chain['valid'] else 409)


@app.get('/api/datasets/<dataset>/records')
def records(dataset):
    status = request.args.get('status', 'quarantined')
    if status not in {'all', 'pending', 'quarantined', 'retained', 'restored', 'review_pending', 'review_confirmed'}:
        raise ValueError('筛选状态无效。')
    try:
        page = int(request.args.get('page', '1'))
        if not 1 <= page <= 100000:
            raise ValueError('页码超出范围。')
    except ValueError:
        raise ValueError('页码无效。')
    page_size = 20
    with core.connect() as db:
        db.execute('BEGIN')
        info = core.dataset_info(db, dataset)
        clause = 'dataset=?' + ('' if status == 'all' else ' AND status=?')
        params = [dataset] + ([] if status == 'all' else ['quarantined' if status.startswith('review_') else status])
        if status in {'review_pending', 'review_confirmed'}:
            last_scan = db.execute("SELECT COALESCE(MAX(id),0) FROM events WHERE dataset=? AND action='screen_reset'", (dataset,)).fetchone()[0]
            polarity = 'NOT ' if status == 'review_pending' else ''
            clause += f''' AND {polarity}EXISTS (SELECT 1 FROM events e WHERE e.id=(
                SELECT MAX(z.id) FROM events z WHERE z.dataset=records.dataset AND z.row_id=records.row_id
                AND z.action IN ('review','confirm_quarantine') AND z.id>?) AND e.current='quarantined')'''
            params.append(last_scan)
        count = db.execute(f'SELECT COUNT(*) FROM records WHERE {clause}', params).fetchone()[0]
        rows = db.execute(f'''SELECT row_id,text,label,status,score,reason FROM records WHERE {clause}
                               ORDER BY score IS NULL,score DESC,row_id LIMIT ? OFFSET ?''',
                          params + [page_size, (page - 1) * page_size]).fetchall()
        decisions = core.review_decision_details(db, dataset)
    return jsonify(total=count, page=page, page_size=page_size, version=info['version'],
                   records=[{**dict(r), **core.review_fields(r['row_id'], decisions)} for r in rows])


@app.post('/api/datasets/<dataset>/screen')
def screen(dataset):
    payload = json_object()
    version = expected_version(payload.get('version'))
    try:
        if isinstance(payload.get('percentage'), bool):
            raise ValueError('比例不能是布尔值。')
        percentage = float(payload.get('percentage', 10))
    except (ValueError, TypeError):
        raise ValueError('隔离比例必须是数字。')
    if not SCREEN_LOCK.acquire(blocking=False):
        return jsonify(error='已有筛查任务正在运行，请稍后再试。'), 409
    try:
        with exclusive(jobs.resource_path()):
            return jsonify(core.screen(dataset, payload.get('method', 'disagreement'), percentage, version))
    finally:
        SCREEN_LOCK.release()


@app.post('/api/datasets/<dataset>/records/<int:row_id>')
def review(dataset, row_id):
    payload = json_object()
    core.change_status(dataset, row_id, payload.get('status', ''), expected_version(payload.get('version')))
    return jsonify(ok=True)


@app.post('/api/datasets/<dataset>/records/<int:row_id>/confirm')
def confirm_quarantine(dataset, row_id):
    payload = json_object()
    return jsonify(confirmed=core.confirm_quarantine(dataset, row_id, expected_version(payload.get('version'))))


@app.post('/api/datasets/<dataset>/records/<int:row_id>/review-session')
def start_review_session(dataset, row_id):
    payload = json_object()
    return jsonify(review_sessions.start(dataset, row_id, expected_version(payload.get('version'))))


@app.post('/api/datasets/<dataset>/records/<int:row_id>/review-session/finish')
def finish_review_session(dataset, row_id):
    payload = json_object()
    return jsonify(review_sessions.finish(dataset, row_id, payload, expected_version(payload.get('version'))))


@app.post('/api/datasets/<dataset>/restore')
def restore_batch(dataset):
    payload = json_object()
    version = expected_version(payload.get('version'))
    ids = payload.get('row_ids')
    if not isinstance(ids, list):
        raise ValueError('样本列表无效。')
    return jsonify(restored=core.restore_batch(dataset, ids, version))


@app.post('/api/datasets/<dataset>/confirm')
def confirm_batch(dataset):
    payload = json_object()
    ids = payload.get('row_ids')
    if not isinstance(ids, list):
        raise ValueError('样本列表无效。')
    return jsonify(confirmed=core.confirm_quarantine_batch(dataset, ids, expected_version(payload.get('version'))))


@app.get('/api/datasets/<dataset>/export')
def export(dataset):
    content, name = core.export_bundle(dataset)
    return send_file(io.BytesIO(content), mimetype='application/zip', as_attachment=True, download_name=name)


@app.post('/api/datasets/<dataset>/fixed-review-package')
def fixed_review_package(dataset):
    """Create an organizer-only bundle from one consistent source snapshot."""
    import blind_review
    payload = json_object()
    if set(payload) != {'version', 'count'}:
        raise ValueError('请提供当前数据版本和队列数量。')
    version = expected_version(payload['version'])
    count = payload['count']
    if type(count) is not int or not 1 <= count <= 500:
        raise ValueError('队列数量须为 1—500。')
    content, _ = core.export_bundle(dataset)
    with zipfile.ZipFile(io.BytesIO(content)) as source_zip:
        manifest = json.loads(source_zip.read('manifest.json'))
    core.require_version(manifest['dataset'], version)
    source_sha = hashlib.sha256(content).hexdigest()
    with tempfile.TemporaryDirectory(prefix='yudun-fixed-review-') as directory:
        root = Path(directory)
        source = root / 'source.zip'
        source.write_bytes(content)
        receipt = blind_review.prepare(source, source_sha, root / 'reviewer', root / 'organizer', count)
        receipt.update(source_export_sha256=source_sha, dataset_version=version,
                       note='仅组织者持有整个包；只将 queue.json 提供给复核者。')
        out = io.BytesIO()
        with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as result:
            result.writestr('queue.json', (root / 'reviewer' / 'queue.json').read_bytes())
            result.writestr('organizer/seal.json', (root / 'organizer' / 'seal.json').read_bytes())
            result.writestr('organizer/source-export.zip', content)
            result.writestr('organizer/receipt.json', json.dumps(receipt, ensure_ascii=False, indent=2).encode('utf-8'))
            result.writestr('说明.txt', ('此包仅供组织者保管。只将 queue.json 提供给复核者；'
                                        'organizer 文件夹包含源数据、编号映射和摘要，不可交给复核者。'
                                        '使用方法见项目 docs/固定队列复核操作手册.md。').encode('utf-8'))
    out.seek(0)
    return send_file(out, mimetype='application/zip', as_attachment=True,
                     download_name=f'fixed-review-organizer-{dataset[:8]}.zip')


@app.post('/api/datasets/<dataset>/fixed-review-apply')
def fixed_review_apply(dataset):
    """Check sealed material before preview or transactional application."""
    import blind_review
    package, results = request.files.get('package'), request.files.get('results')
    package_sha, results_sha = request.form.get('package_sha', ''), request.form.get('results_sha', '')
    action = request.form.get('action')
    if not package or not results or action not in ('preview', 'apply'):
        raise ValueError('请选择组织者包和复核结果。')
    raw = package.read(90 * 1024 * 1024 + 1)
    result_raw = results.read(blind_review.MAX_MEMBER + 1)
    if (len(raw) > 90 * 1024 * 1024 or len(result_raw) > blind_review.MAX_MEMBER
            or not re.fullmatch(r'[0-9a-f]{64}', package_sha)
            or not re.fullmatch(r'[0-9a-f]{64}', results_sha)
            or hashlib.sha256(raw).hexdigest() != package_sha
            or hashlib.sha256(result_raw).hexdigest() != results_sha):
        raise ValueError('文件过大或与预览摘要不一致，请重新选择。')
    required = {'queue.json', 'organizer/seal.json', 'organizer/source-export.zip', 'organizer/receipt.json', '说明.txt'}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (len(entries) != len(required) or {x.filename for x in entries} != required
                    or any(x.is_dir() or x.flag_bits & 1 or x.file_size > blind_review.MAX_EXPORT for x in entries)
                    or sum(x.file_size for x in entries) > 96 * 1024 * 1024
                    or archive.getinfo('organizer/receipt.json').file_size > 65536
                    or archive.getinfo('queue.json').file_size > blind_review.MAX_MEMBER
                    or archive.getinfo('organizer/seal.json').file_size > blind_review.MAX_MEMBER):
                raise ValueError('组织者包内容或大小无效。')
            receipt = json.loads(archive.read('organizer/receipt.json'))
            if not isinstance(receipt, dict):
                raise ValueError('组织者回执格式无效。')
            with tempfile.TemporaryDirectory(prefix='yudun-apply-') as directory:
                root = Path(directory)
                source, queue, seal, result = (root / x for x in ('source.zip', 'queue.json', 'seal.json', 'results.json'))
                for path, member in ((source, 'organizer/source-export.zip'), (queue, 'queue.json'), (seal, 'organizer/seal.json')):
                    path.write_bytes(archive.read(member))
                result.write_bytes(result_raw)
                spec = importlib.util.spec_from_file_location('yudun_apply_review', Path(__file__).resolve().parents[1] / 'scripts' / 'apply_blind_review.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                args = (source, receipt.get('source_export_sha256', ''), queue, receipt.get('queue_sha256', ''),
                        seal, receipt.get('seal_sha256', ''), result, results_sha)
                verified = module.validate_materials(*args)
                if verified['seal']['dataset'] != dataset:
                    raise ValueError('组织者包不属于当前数据集。')
                events, items = verified['report']['events'], verified['items']
                if len(events) != len(items) or not verified['selected']:
                    raise ValueError('队列尚未完成或没有可应用的复核决定。')
                summary = {'total': len(items), 'apply_count': len(verified['selected']),
                           'skipped': len(items) - len(verified['selected']),
                           'package_sha256': package_sha, 'results_sha256': results_sha,
                           'queue_sha256': receipt['queue_sha256']}
                if action == 'apply':
                    summary['result'] = module.apply(core.DATABASE, *args, expected_dataset=dataset)
                return jsonify(summary)
    except (zipfile.BadZipFile, KeyError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('组织者包或复核结果格式无效。') from exc


@app.get('/api/datasets/<dataset>/evaluation')
def get_evaluation(dataset):
    return jsonify(core.latest_evaluation(dataset))


@app.post('/api/datasets/<dataset>/evaluation')
def evaluate(dataset):
    file = request.files.get('file')
    if not file or not file.filename or not file.filename.lower().endswith(('.csv', '.jsonl')):
        raise ValueError('请选择评测集 CSV 或 JSONL 文件。')
    try:
        version = expected_version(int(request.form.get('version', '')))
    except (ValueError, TypeError):
        raise ValueError('缺少有效的数据版本，请刷新页面后重试。')
    if not SCREEN_LOCK.acquire(blocking=False):
        return jsonify(error='已有筛查或评测任务正在运行，请稍后再试。'), 409
    try:
        with exclusive(jobs.resource_path()):
            return jsonify(core.evaluate_dataset(dataset, Path(file.filename).name, file.read(), version))
    finally:
        SCREEN_LOCK.release()


@app.post('/api/datasets/<dataset>/evaluation/jobs')
def submit_evaluation_job(dataset):
    import evaluation_jobs
    file = request.files.get('file')
    if not file or not file.filename:
        raise ValueError('请选择独立评测文件。')
    try:
        version = expected_version(int(request.form.get('version', '')))
        seeds = json.loads(request.form.get('seeds', '[7,19,43]'))
        steps = int(request.form.get('steps', '375'))
    except (ValueError, TypeError):
        raise ValueError('评估版本、种子或预算参数无效。')
    item, created = evaluation_jobs.submit(dataset, Path(file.filename).name, file.read(), version,
                                           request.headers.get('Idempotency-Key'), seeds=seeds, steps=steps,
                                           execution_profile=request.form.get('execution_profile', 'reference_fp32'))
    response = jsonify(item); response.status_code = 202 if created else 200
    response.headers['Location'] = f"/api/jobs/{item['id']}"
    return response


@app.get('/api/datasets/<dataset>/evaluation/report')
def download_evaluation(dataset):
    result = core.latest_evaluation(dataset)
    if result is None:
        return jsonify(error='尚无完成的独立评估报告。'), 404
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    return send_file(io.BytesIO(content), mimetype='application/json', as_attachment=True,
                     download_name=f'evaluation-{dataset[:8]}.json')


@app.post('/api/datasets/<dataset>/jobs')
def submit_job(dataset):
    payload = json_object()
    item, created = jobs.submit(dataset, payload.get('method'), payload.get('percentage'),
                                expected_version(payload.get('version')), request.headers.get('Idempotency-Key'),
                                execution_profile=payload.get('execution_profile', 'reference_fp32'))
    response = jsonify(item)
    response.status_code = 202 if created else 200
    response.headers['Location'] = f"/api/jobs/{item['id']}"
    return response


@app.get('/api/jobs')
def list_jobs():
    return jsonify(jobs.listing(request.args.get('dataset')))


@app.get('/api/jobs/<job_id>')
def get_job(job_id):
    return jsonify(jobs.get(job_id))


@app.post('/api/jobs/<job_id>/cancel')
def cancel_job(job_id):
    return jsonify(jobs.cancel(job_id))


@app.post('/api/jobs/<job_id>/retry')
def retry_job(job_id):
    return jsonify(jobs.retry(job_id))


@app.get('/api/health')
def health():
    runtime = jobs.listing()
    return jsonify(status='ok', worker_online=runtime['worker_online'],
                   mode='single_host_local', checkpoint_scope={'trained_screening': 'optimizer_steps_and_complete_scores',
                   'evaluation': 'optimizer_steps_and_per_run_results', 'other_screening': 'complete_scores'},
                   audit_chain={'algorithm': core.AUDIT_ALGORITHM, 'scope': 'per_dataset',
                                'tamper_evidence': 'hash_chain_only_no_external_anchor'},
                   security_headers={'csp': 'default-src self', 'frame': 'deny', 'referrer': 'no-referrer'},
                   authentication='local_session_token_not_multi_user_rbac')


def main(argv=None):
    import argparse
    from waitress import serve
    parser = argparse.ArgumentParser(description='语盾本地服务；固定回环地址，不支持公网或多租户部署。')
    parser.add_argument('--database', type=Path, default=core.DATABASE)
    parser.add_argument('--port', type=int, default=int(os.environ.get('YUDUN_PORT', '8765')))
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('端口须在1—65535之间。')
    core.DATABASE = args.database.resolve()
    if not core.DATABASE.is_file():
        parser.error('数据库不存在；首次部署请先执行 scripts\\initialize_workspace.py，避免路径拼错创建空工作区。')
    # A second HTTP process would use a different local-session token. Lock only
    # this workspace; worker leadership and the compute lease remain separate.
    with exclusive(core.DATABASE.parent / 'server.lock'):
        jobs.init()
        print(f'语盾本地服务已启动：127.0.0.1:{args.port}，数据库：{core.DATABASE}', flush=True)
        serve(app, host='127.0.0.1', port=args.port, threads=4,
              max_request_body_size=96 * 1024 * 1024, channel_timeout=60,
              clear_untrusted_proxy_headers=True)


if __name__ == '__main__':
    main()
