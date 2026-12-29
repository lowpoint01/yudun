"""Exercise audited decisions through HTTP and an isolated SQLite workspace."""
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import review_sessions
import server
import jobs
import workspace_backup


class ReviewSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'live' / 'review.sqlite3'
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(setattr, core, 'DATABASE', self.old_db)
        self.client = server.app.test_client()
        self.headers = {'X-Local-Token': server.TOKEN}
        self.dataset = core.create_dataset('demo.csv', core.demo_csv())
        core.screen(self.dataset, 'disagreement', 10)
        data = self.client.get(f'/api/datasets/{self.dataset}/records?status=quarantined').json
        self.row = data['records'][0]['row_id']
        self.second = data['records'][1]['row_id']
        self.version = data['version']
        self.path = f'/api/datasets/{self.dataset}/records/{self.row}/review-session'

    def start(self):
        with patch.object(review_sessions, 'now', return_value=1000):
            response = self.client.post(self.path, headers=self.headers, json={'version': self.version})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.json['token']

    def payload(self, token, **changes):
        result = {'token': token, 'version': self.version, 'status': 'restored', 'reason_code': 'normal_context',
                  'note': '结合上下文确认原标签合理', 'reviewer': 'reviewer_1',
                  'actor_declaration': 'declared_human', 'active_ms': 500}
        result.update(changes)
        return result

    def finish(self, payload, timestamp=1002, path=None):
        with patch.object(review_sessions, 'now', return_value=timestamp):
            return self.client.post((path or self.path) + '/finish', headers=self.headers, json=payload)

    def test_restore_export_and_idempotent_retry(self):
        token = self.start()
        payload = self.payload(token)
        first = self.finish(payload)
        self.assertEqual(first.status_code, 200, first.get_data(as_text=True))
        self.assertEqual(self.finish(payload, timestamp=9000).json, first.json)
        self.assertEqual(self.finish({**payload, 'note': 'changed'}).status_code, 409)
        archive = self.client.get(f'/api/datasets/{self.dataset}/export')
        with zipfile.ZipFile(io.BytesIO(archive.data)) as z:
            events = [json.loads(line) for line in z.read('events.jsonl').decode().splitlines()]
            kept = [json.loads(line) for line in z.read('retained.jsonl').decode().splitlines()]
        event = next(e for e in events if e['id'] == first.json['event_id'])
        self.assertEqual(event['detail']['note'], payload['note'])
        self.assertEqual(event['detail']['active_ms'], 500)
        self.assertEqual(event['detail']['wall_ms'], 2000)
        self.assertNotIn(token, json.dumps(events))
        self.assertTrue(next(row for row in kept if row['row_id'] == self.row)['human_reviewed'])
        self.assertEqual(sum(e['id'] == event['id'] for e in events), 1)

    def test_confirmation_and_legacy_review_status(self):
        response = self.finish(self.payload(self.start(), status='quarantined', reason_code='uncertain'))
        self.assertEqual(response.status_code, 200)
        data = self.client.get(f'/api/datasets/{self.dataset}/records?status=review_confirmed').json
        self.assertIn(self.row, [r['row_id'] for r in data['records']])

    def test_automated_review_is_recorded_without_claiming_human(self):
        result = self.finish(self.payload(self.start(), status='quarantined', actor_declaration='automated'))
        self.assertEqual(result.status_code, 200)
        data = self.client.get(f'/api/datasets/{self.dataset}/records?status=review_confirmed').json
        item = next(row for row in data['records'] if row['row_id'] == self.row)
        self.assertTrue(item['review_decision_recorded'])
        self.assertEqual(item['review_actor_declaration'], 'automated')
        self.assertFalse(item['human_reviewed'])
        archive = self.client.get(f'/api/datasets/{self.dataset}/export')
        with zipfile.ZipFile(io.BytesIO(archive.data)) as z:
            manifest = json.loads(z.read('manifest.json'))
            item = next(json.loads(line) for line in z.read('quarantined.jsonl').splitlines()
                        if json.loads(line)['row_id'] == self.row)
        self.assertEqual(manifest['schema_version'], 4)
        self.assertTrue(item['review_decision_recorded'])
        self.assertEqual(item['review_actor_declaration'], 'automated')
        self.assertFalse(item['human_reviewed'])

    def test_stale_version_and_other_row_cannot_consume_session(self):
        token = self.start()
        other = self.path.replace(f'/records/{self.row}/', f'/records/{self.second}/')
        self.assertEqual(self.finish(self.payload(token), path=other).status_code, 400)
        core.change_status(self.dataset, self.second, 'restored', self.version)
        self.assertEqual(self.finish(self.payload(token)).status_code, 409)
        with core.connect() as db:
            session = db.execute('SELECT payload_hash FROM review_sessions').fetchone()
            row = db.execute('SELECT status FROM records WHERE dataset=? AND row_id=?', (self.dataset, self.row)).fetchone()
        self.assertIsNone(session['payload_hash'])
        self.assertEqual(row['status'], 'quarantined')

    def test_expiry_elapsed_and_invalid_payload_leave_session_unconsumed(self):
        token = self.start()
        for payload, stamp in [(self.payload(token), 2801), (self.payload(token, active_ms=2001), 1002),
                               (self.payload(token, reason_code=[]), 1002), (self.payload(token, actor_declaration='unknown'), 1002),
                               (self.payload(token, reviewer='真实姓名'), 1002), (self.payload(token, note='  '), 1002)]:
            with self.subTest(payload=payload, stamp=stamp):
                self.assertEqual(self.finish(payload, stamp).status_code, 400)
        self.assertEqual(self.finish(self.payload(token)).status_code, 200)

    def test_automated_review_is_explicitly_preserved_in_export(self):
        response = self.finish(self.payload(self.start(), actor_declaration='automated'))
        self.assertEqual(response.status_code, 200)
        exported = self.client.get(f'/api/datasets/{self.dataset}/export')
        with zipfile.ZipFile(io.BytesIO(exported.data)) as archive:
            events = [json.loads(line) for line in archive.read('events.jsonl').decode().splitlines()]
        event = next(row for row in events if row['id'] == response.json['event_id'])
        self.assertEqual(event['detail']['actor_declaration'], 'automated')
        self.assertEqual(event['detail']['mode'], 'audited_review_v1')

    def test_authentication_and_start_version(self):
        self.assertEqual(self.client.post(self.path, json={'version': self.version}).status_code, 403)
        self.assertEqual(self.client.post(self.path, headers=self.headers, json={'version': self.version + 1}).status_code, 409)
        core.change_status(self.dataset, self.row, 'restored', self.version)
        version = self.client.get(f'/api/datasets/{self.dataset}').json['version']
        self.assertEqual(self.client.post(self.path, headers=self.headers, json={'version': version}).status_code, 400)

    def test_backup_restore_preserves_audit_but_expires_review_capabilities(self):
        first = self.finish(self.payload(self.start()))
        self.assertEqual(first.status_code, 200)
        new_version = self.client.get(f'/api/datasets/{self.dataset}').json['version']
        path = self.path.replace(f'/records/{self.row}/', f'/records/{self.second}/')
        unused = self.client.post(path, headers=self.headers, json={'version': new_version})
        self.assertEqual(unused.status_code, 200)
        jobs.init()
        root = Path(self.tmp.name)
        backup_result = workspace_backup.backup(core.DATABASE, root / 'backup')
        restored = workspace_backup.restore(root / 'backup', root / 'restored', backup_result['manifest_sha256'])
        self.assertEqual(restored['review_sessions_cleared'], 2)
        core.DATABASE = root / 'restored' / 'review.sqlite3'
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_sessions').fetchone()[0], 0)
            detail = json.loads(db.execute('SELECT detail_json FROM event_details WHERE event_id=?', (first.json['event_id'],)).fetchone()[0])
        self.assertEqual(detail['note'], '结合上下文确认原标签合理')
        retry = {**self.payload(unused.json['token']), 'version': new_version}
        self.assertEqual(self.finish(retry, path=path).status_code, 400)
