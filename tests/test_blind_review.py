"""End-to-end checks for sealed queue, review decisions and atomic application."""
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'scripts')]
import blind_review as blind
import apply_blind_review as apply
import evaluate_blind_review as evaluation
import core
import server
import jobs


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class BlindReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old_db = core.DATABASE
        self.addCleanup(setattr, core, 'DATABASE', self.old_db)
        core.DATABASE = self.root / 'source.sqlite3'
        self.dataset = core.create_dataset('synthetic.csv', core.demo_csv())
        core.screen(self.dataset, 'spectral', 10)
        raw, _ = core.export_bundle(self.dataset)
        self.source = self.root / 'source.zip'
        self.source.write_bytes(raw)
        self.source_sha = digest(raw)
        self.public, self.private = self.root / 'reviewer', self.root / 'coordinator'
        self.prepared = blind.prepare(self.source, self.source_sha, self.public, self.private, 3)
        self.queue = self.public / 'queue.json'
        self.seal = self.private / 'seal.json'
        self.app = blind.make_app(self.queue, self.prepared['queue_sha256'], self.public / 'decisions.sqlite3')
        self.client = self.app.test_client()
        page = self.client.get('/').get_data(as_text=True)
        self.token = re.search(r'name="local-token" content="([^"]+)"', page).group(1)
        self.headers = {'X-Local-Token': self.token}

    def current(self):
        response = self.client.post('/api/current', headers=self.headers)
        self.assertEqual(response.status_code, 200)
        return response.json

    def decide(self, item, request_id, decision, actor='declared_human'):
        payload = {'session': item['session'], 'request_id': request_id, 'decision': decision,
                   'reason': 'uncertain', 'note': '上下文需要复核', 'reviewer': 'r1',
                   'actor': actor, 'active_ms': 0}
        return self.client.post('/api/decision', json=payload, headers=self.headers), payload

    def save_results(self):
        result = self.client.get('/api/results')
        self.assertEqual(result.status_code, 200)
        path = self.root / 'results.json'
        path.write_bytes(result.data)
        return path, digest(result.data)

    def apply(self, result, result_sha):
        return apply.apply(core.DATABASE, self.source, self.source_sha, self.queue,
                           self.prepared['queue_sha256'], self.seal, self.prepared['seal_sha256'], result, result_sha)

    def test_queue_hides_mapping_and_fixed_order_is_sealed(self):
        queue = json.loads(self.queue.read_bytes())
        seal = json.loads(self.seal.read_bytes())
        self.assertNotIn('source_map', queue)
        self.assertEqual(set(queue['items'][0]), {'id', 'text', 'label', 'score', 'reason'})
        self.assertEqual(len(seal['source_map']), 3)
        self.assertEqual(self.client.post('/api/current').status_code, 403)
        self.assertEqual(self.client.get('/api/current').status_code, 405)
        with self.assertRaises(ValueError):
            blind.load_queue(self.queue, '0' * 64)
        with self.assertRaises(ValueError):
            blind.prepare(self.source, self.source_sha, self.public, self.private, 3)

    def test_order_skip_replay_and_atomic_apply(self):
        first = self.current()
        response, payload = self.decide(first, '1' * 32, 'restore')
        self.assertEqual(response.status_code, 200)
        retry = self.client.post('/api/decision', json=payload, headers=self.headers)
        self.assertTrue(retry.json['replay'])
        conflict = self.client.post('/api/decision', json={**payload, 'decision': 'skip'}, headers=self.headers)
        self.assertEqual(conflict.status_code, 409)
        second = self.current()
        self.assertEqual(self.decide(second, '2' * 32, 'skip', 'automated')[0].status_code, 200)
        result, result_sha = self.save_results()
        with self.assertRaisesRegex(ValueError, '队列尚未结束'):
            self.apply(result, result_sha)
        third = self.current()
        self.assertEqual(self.decide(third, '5' * 32, 'skip', 'automated')[0].status_code, 200)
        result, result_sha = self.save_results()
        applied = self.apply(result, result_sha)
        self.assertEqual((applied['applied'], applied['skipped'], applied['unfinished']), (1, 2, 0))
        seal = json.loads(self.seal.read_bytes())
        with core.connect() as db:
            self.assertTrue(core.verify_audit_chain(db, self.dataset)['valid'])
            first_row = seal['source_map'][first['item']['id']]
            skipped = seal['source_map'][second['item']['id']]
            self.assertEqual(db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (self.dataset, first_row)).fetchone()[0], 'restored')
            self.assertEqual(db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (self.dataset, skipped)).fetchone()[0], 'quarantined')
            event = db.execute('SELECT detail_json FROM event_details ORDER BY event_id DESC LIMIT 1').fetchone()
            self.assertEqual(json.loads(event[0])['actor_declaration'], 'declared_human')
        with self.assertRaises(core.VersionConflict):
            self.apply(result, result_sha)

    def test_stale_source_and_tampered_results_never_partially_apply(self):
        first = self.current()
        self.assertEqual(self.decide(first, '3' * 32, 'restore')[0].status_code, 200)
        second = self.current()
        self.assertEqual(self.decide(second, '4' * 32, 'quarantine', 'automated')[0].status_code, 200)
        third = self.current()
        self.assertEqual(self.decide(third, '5' * 32, 'skip', 'automated')[0].status_code, 200)
        result, result_sha = self.save_results()
        value = json.loads(result.read_bytes())
        value['events'][1]['payload']['decision'] = 'restore'
        bad = self.root / 'tampered.json'
        bad.write_bytes(blind.canonical(value))
        with self.assertRaisesRegex(ValueError, '摘要'):
            self.apply(bad, digest(bad.read_bytes()))
        with core.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM records WHERE dataset=? AND status='restored'", (self.dataset,)).fetchone()[0], 0)
        seal = json.loads(self.seal.read_bytes())
        core.change_status(self.dataset, seal['source_map'][second['item']['id']], 'restored')
        with self.assertRaises(core.VersionConflict):
            self.apply(result, result_sha)
        with core.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM records WHERE dataset=? AND status='restored'", (self.dataset,)).fetchone()[0], 1)

    def test_http_rejects_cross_origin_and_bad_request(self):
        self.assertEqual(self.client.post('/api/current', headers={**self.headers, 'Origin': 'http://evil.example'}).status_code, 403)
        item = self.current()
        payload = {'session': item['session'], 'request_id': 'a' * 32, 'decision': 'skip', 'reason': [],
                   'note': 'x', 'reviewer': 'r', 'actor': 'automated', 'active_ms': 0}
        self.assertEqual(self.client.post('/api/decision', headers=self.headers, json=payload).status_code, 400)
        self.assertEqual(self.client.get('/api/results').json['completed'], 0)

    def test_organizer_package_api_binds_snapshot_and_rejects_stale_version(self):
        client = server.app.test_client()
        with core.connect() as db:
            version = core.dataset_info(db, self.dataset)['version']
        url = f'/api/datasets/{self.dataset}/fixed-review-package'
        headers = {'X-Local-Token': server.TOKEN}
        self.assertEqual(client.post(url, json={'version': version, 'count': 3}).status_code, 403)
        self.assertEqual(client.post(url, headers=headers, json={'version': version + 1, 'count': 3}).status_code, 409)
        self.assertEqual(client.post(url, headers=headers, json={'version': version, 'count': 13}).status_code, 400)
        response = client.post(url, headers=headers, json={'version': version, 'count': 3})
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.data)) as archive:
            self.assertEqual(set(archive.namelist()), {'queue.json', 'organizer/seal.json', 'organizer/source-export.zip', 'organizer/receipt.json', '说明.txt'})
            receipt = json.loads(archive.read('organizer/receipt.json'))
            seal = json.loads(archive.read('organizer/seal.json'))
            self.assertEqual(digest(archive.read('queue.json')), receipt['queue_sha256'])
            self.assertEqual(digest(archive.read('organizer/seal.json')), receipt['seal_sha256'])
            self.assertEqual(digest(archive.read('organizer/source-export.zip')), receipt['source_export_sha256'])
            self.assertEqual(seal['dataset'], self.dataset)
            self.assertEqual(seal['dataset_version'], version)
            self.assertEqual(receipt['count'], 3)
        first_row = next(iter(seal['source_map'].values()))
        core.confirm_quarantine(self.dataset, first_row, version)
        with core.connect() as db:
            new_version = core.dataset_info(db, self.dataset)['version']
        self.assertEqual(client.post(url, headers=headers, json={'version': new_version, 'count': 3}).status_code, 400)

    def test_workspace_ui_downloads_fixed_review_package(self):
        import os
        if os.environ.get('YUDUN_BROWSER_TESTS') != '1':
            self.skipTest('Set YUDUN_BROWSER_TESTS=1 with Playwright Chromium installed')
        from playwright.sync_api import sync_playwright, expect
        from werkzeug.serving import make_server
        jobs.init()
        httpd = make_server('127.0.0.1', 0, server.app, threaded=True)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        errors = []
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={'width': 1440, 'height': 900})
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(f'http://127.0.0.1:{httpd.server_port}')
                expect(page.locator('#datasets option')).to_have_count(2)
                page.select_option('#datasets', self.dataset)
                expect(page.locator('#stat-quarantined')).to_have_text('12')
                self.assertEqual(page.locator('#method').input_value(), '')
                expect(page.locator('#screen')).to_be_disabled()
                page.locator('#fixed-count').fill('3')
                expect(page.locator('#fixed-create')).to_be_enabled()
                with page.expect_download() as download:
                    page.locator('#fixed-create').click()
                package_path = self.root / 'organizer.zip'
                download.value.save_as(str(package_path))
                with zipfile.ZipFile(package_path) as archive:
                    self.assertEqual(len(json.loads(archive.read('queue.json'))['items']), 3)
                mobile = browser.new_page(viewport={'width': 390, 'height': 844})
                mobile.on('pageerror', lambda error: errors.append(str(error)))
                mobile.goto(f'http://127.0.0.1:{httpd.server_port}')
                expect(mobile.locator('#datasets option')).to_have_count(2)
                mobile.select_option('#datasets', self.dataset)
                expect(mobile.locator('#stat-quarantined')).to_have_text('12')
                self.assertLessEqual(mobile.evaluate('document.documentElement.scrollWidth'), 390)
                mobile.locator('.side-nav a[href="#fixed-review"]').click()
                expect(mobile.locator('.side-nav a[href="#fixed-review"]')).to_have_attribute('aria-current', 'location')
                browser.close()
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
        self.assertEqual(errors, [])

    def test_organizer_package_runs_and_applies_to_its_source_snapshot(self):
        client = server.app.test_client()
        with core.connect() as db:
            version = core.dataset_info(db, self.dataset)['version']
        response = client.post(f'/api/datasets/{self.dataset}/fixed-review-package',
                               headers={'X-Local-Token': server.TOKEN}, json={'version': version, 'count': 3})
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.data)) as archive:
            receipt = json.loads(archive.read('organizer/receipt.json'))
            source, queue, seal = (self.root / 'ui-source.zip', self.root / 'ui-queue.json', self.root / 'ui-seal.json')
            source.write_bytes(archive.read('organizer/source-export.zip'))
            queue.write_bytes(archive.read('queue.json'))
            seal.write_bytes(archive.read('organizer/seal.json'))
        review_app = blind.make_app(queue, receipt['queue_sha256'], self.root / 'ui-decisions.sqlite3')
        review_client = review_app.test_client()
        token = re.search(r'name="local-token" content="([^"]+)"', review_client.get('/').get_data(as_text=True)).group(1)
        headers = {'X-Local-Token': token}
        for index, decision in enumerate(('restore', 'skip', 'skip')):
            current = review_client.post('/api/current', headers=headers).json
            payload = {'session': current['session'], 'request_id': f'{index + 1:032x}', 'decision': decision,
                       'reason': 'uncertain', 'note': '自动化验收', 'reviewer': 'auto', 'actor': 'automated', 'active_ms': 0}
            self.assertEqual(review_client.post('/api/decision', headers=headers, json=payload).status_code, 200)
        results_raw = review_client.get('/api/results').data
        results = self.root / 'ui-results.json'
        results.write_bytes(results_raw)
        url = f'/api/datasets/{self.dataset}/fixed-review-apply'
        def send(action, package_bytes=response.data, result_hash=None):
            return client.post(url, headers={'X-Local-Token': server.TOKEN}, data={
                'package': (io.BytesIO(package_bytes), 'organizer.zip'),
                'results': (io.BytesIO(results_raw), 'results.json'),
                'package_sha': digest(package_bytes), 'results_sha': result_hash or digest(results_raw),
                'action': action}, content_type='multipart/form-data')
        self.assertEqual(send('preview', result_hash='0' * 64).status_code, 400)
        preview = send('preview')
        self.assertEqual(preview.status_code, 200, preview.get_data(as_text=True))
        self.assertEqual((preview.json['apply_count'], preview.json['skipped']), (1, 2))
        with core.connect() as db:
            self.assertEqual(core.dataset_info(db, self.dataset)['restored'], 0)
        import os
        if os.environ.get('YUDUN_BROWSER_TESTS') != '1':
            self.skipTest('Set YUDUN_BROWSER_TESTS=1 with Playwright Chromium installed')
        from playwright.sync_api import sync_playwright, expect
        from werkzeug.serving import make_server
        package_file = self.root / 'organizer.zip'
        package_file.write_bytes(response.data)
        httpd = make_server('127.0.0.1', 0, server.app, threaded=True)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page()
                page.on('dialog', lambda dialog: dialog.accept())
                page.goto(f'http://127.0.0.1:{httpd.server_port}')
                page.select_option('#datasets', self.dataset)
                expect(page.locator('#stat-quarantined')).to_have_text('12')
                page.locator('#fixed-package').set_input_files(str(package_file))
                page.locator('#fixed-results').set_input_files(str(results))
                page.locator('#fixed-apply-form button').click()
                expect(page.locator('#fixed-apply-status')).to_contain_text('已回写 1 条', timeout=15000)
                browser.close()
        finally:
            httpd.shutdown(); thread.join(timeout=5); httpd.server_close()
        self.assertEqual(send('apply').status_code, 409)
        with core.connect() as db:
            self.assertEqual(core.dataset_info(db, self.dataset)['restored'], 1)

    def test_separate_truth_evaluation_counts_skips_and_unprocessed(self):
        first = self.current()
        self.assertEqual(self.decide(first, 'a' * 32, 'restore')[0].status_code, 200)
        second = self.current()
        self.assertEqual(self.decide(second, 'b' * 32, 'skip', 'automated')[0].status_code, 200)
        result, result_sha = self.save_results()
        seal = json.loads(self.seal.read_bytes())
        truth = {'schema': 'yudun.simulation-truth.v1', 'source_export_sha256': self.source_sha,
                 'rows': {str(row): row == seal['source_map'][first['item']['id']] for row in seal['source_map'].values()}}
        truth_path = self.root / 'truth.json'
        truth_path.write_bytes(blind.canonical(truth))
        report = evaluation.evaluate(self.source, self.source_sha, self.queue, self.prepared['queue_sha256'],
                                     self.seal, self.prepared['seal_sha256'], result, result_sha,
                                     truth_path, digest(truth_path.read_bytes()))
        self.assertEqual(report['counts']['injected_restored'], 1)
        self.assertEqual(report['counts']['injected_decided'], 1)
        self.assertEqual(report['counts']['skip'], 1)
        self.assertEqual(report['counts']['unprocessed'], 1)
        self.assertEqual(report['counts']['automated'], 1)
        truth['rows'].pop(str(seal['source_map'][second['item']['id']]))
        truth_path.write_bytes(blind.canonical(truth))
        with self.assertRaisesRegex(ValueError, '真值缺失'):
            evaluation.evaluate(self.source, self.source_sha, self.queue, self.prepared['queue_sha256'],
                                self.seal, self.prepared['seal_sha256'], result, result_sha,
                                truth_path, digest(truth_path.read_bytes()))

    def test_real_browser_completes_review_without_loading_research_pages(self):
        import os
        if os.environ.get('YUDUN_BROWSER_TESTS') != '1':
            self.skipTest('Set YUDUN_BROWSER_TESTS=1 with Playwright Chromium installed')
        from playwright.sync_api import sync_playwright
        from werkzeug.serving import make_server
        httpd = make_server('127.0.0.1', 0, self.app)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        address = f'http://127.0.0.1:{httpd.server_port}'
        errors, external = [], []
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.on('pageerror', lambda error: errors.append(str(error)))
                def route_request(route):
                    if route.request.url.startswith(address + '/'):
                        route.continue_()
                    else:
                        external.append(route.request.url)
                        route.abort()
                page.route('**/*', route_request)
                page.goto(address)
                page.locator('#sample').wait_for(state='visible')
                page.select_option('#decision', 'skip')
                page.select_option('#reason', 'uncertain')
                page.locator('#note').fill('自动化流程演练')
                page.locator('#reviewer').fill('auto')
                page.select_option('#actor', 'automated')
                page.locator('#submit').click()
                page.get_by_text('已处理 1 / 3 条').wait_for()
                self.assertEqual(page.locator('#error').inner_text(), '')
                browser.close()
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(external, [])
        self.assertEqual(self.client.get('/api/results').json['events'][0]['payload']['actor'], 'automated')

    def test_browser_retries_after_saved_decision_next_item_network_failure(self):
        import os
        if os.environ.get('YUDUN_BROWSER_TESTS') != '1':
            self.skipTest('Set YUDUN_BROWSER_TESTS=1 with Playwright Chromium installed')
        from playwright.sync_api import sync_playwright
        from werkzeug.serving import make_server
        httpd = make_server('127.0.0.1', 0, self.app)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                calls = []
                def fail_once(route):
                    calls.append(1)
                    if len(calls) == 2:
                        route.abort()
                    else:
                        route.continue_()
                page.route('**/api/current', fail_once)
                page.goto(f'http://127.0.0.1:{httpd.server_port}')
                page.locator('#sample').wait_for(state='visible')
                page.select_option('#decision', 'skip')
                page.select_option('#reason', 'uncertain')
                page.locator('#note').fill('断线恢复演练')
                page.locator('#reviewer').fill('auto')
                page.select_option('#actor', 'automated')
                page.locator('#submit').click()
                page.get_by_text('提交结果未知，请再次点击以安全重试同一决定。').wait_for()
                page.locator('#submit').click()
                page.get_by_text('已处理 1 / 3 条').wait_for()
                browser.close()
        finally:
            httpd.shutdown()
            thread.join(timeout=5)
        result = self.client.get('/api/results').json
        self.assertEqual(result['completed'], 1)
        self.assertEqual(len(result['events']), 1)


if __name__ == '__main__':
    unittest.main()
