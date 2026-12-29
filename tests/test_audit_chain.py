"""Tamper-evident audit chain: hashes, API, export and batch paths."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import server


class AuditChainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = core.DATABASE
        core.DATABASE = Path(self.temp.name) / 'review.sqlite3'
        self.client = server.app.test_client()
        self.headers = {'X-Local-Token': server.TOKEN}
        self.dataset = core.create_dataset('fixture.csv', core.demo_csv())
        core.screen(self.dataset, 'spectral', 10)
        with core.connect() as db:
            row = db.execute("SELECT row_id FROM records WHERE dataset=? AND status='quarantined' ORDER BY row_id LIMIT 1",
                             (self.dataset,)).fetchone()[0]
        self.row = row

    def tearDown(self):
        core.DATABASE = self.old
        self.temp.cleanup()

    def chain(self):
        with core.connect() as db:
            db.execute('BEGIN')
            return core.verify_audit_chain(db, self.dataset)

    def test_chain_is_valid_and_covers_review_and_batch_restore(self):
        core.confirm_quarantine_batch(self.dataset, [self.row])
        core.change_status(self.dataset, self.row, 'restored')
        with core.connect() as db:
            db.execute('BEGIN')
            chain = core.verify_audit_chain(db, self.dataset)
        self.assertTrue(chain['valid'], chain)
        self.assertGreaterEqual(chain['count'], 4)
        self.assertRegex(chain['head'], r'^[0-9a-f]{64}$')

    def test_batch_restore_is_recorded_into_the_chain(self):
        core.restore_batch(self.dataset, [self.row])
        self.assertTrue(self.chain()['valid'], self.chain())

    def test_tampered_event_is_detected_and_export_refuses(self):
        with core.connect() as db:
            event = db.execute('SELECT MAX(id) FROM events WHERE dataset=?', (self.dataset,)).fetchone()[0]
            db.execute("UPDATE events SET current='restored' WHERE id=?", (event,))
        chain = self.chain()
        self.assertFalse(chain['valid'])
        self.assertEqual(chain['broken_at'], event)
        self.assertEqual(chain['reason'], 'event_hash_mismatch')
        with self.assertRaisesRegex(ValueError, '审计事件链'):
            core.export_bundle(self.dataset)
        response = self.client.get(f'/api/datasets/{self.dataset}/audit')
        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.get_json()['valid'])

    def test_audit_api_returns_events_and_hashes(self):
        response = self.client.get(f'/api/datasets/{self.dataset}/audit')
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertTrue(payload['valid'])
        self.assertEqual(payload['algorithm'], core.AUDIT_ALGORITHM)
        self.assertEqual(len(payload['events']), payload['count'])
        self.assertEqual(payload['events'][0]['action'], 'import')
        self.assertRegex(payload['events'][0]['hash'], r'^[0-9a-f]{64}$')

    def test_missing_existing_hash_is_not_backfilled_on_reconnect(self):
        with core.connect() as db:
            event = db.execute('SELECT MAX(id) FROM events WHERE dataset=?', (self.dataset,)).fetchone()[0]
            db.execute('UPDATE events SET hash=NULL WHERE id=?', (event,))
        chain = self.chain()
        self.assertFalse(chain['valid'])
        self.assertEqual(chain['broken_at'], event)
        with core.connect() as db:
            self.assertIsNone(db.execute('SELECT hash FROM events WHERE id=?', (event,)).fetchone()[0])
            with self.assertRaisesRegex(ValueError, '缺少摘要'):
                core.record_event(db, self.dataset, 'unexpected')
        with self.assertRaisesRegex(ValueError, '审计事件链'):
            core.export_bundle(self.dataset)

    def test_export_manifest_carries_the_chain_head(self):
        content, _ = core.export_bundle(self.dataset)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            events = [json.loads(line) for line in archive.read('events.jsonl').splitlines()]
        self.assertTrue(manifest['audit_chain']['valid'])
        self.assertEqual(manifest['audit_chain']['count'], len(events))
        self.assertEqual(manifest['audit_chain']['head'], events[-1]['hash'])

    def test_legacy_database_without_chain_columns_is_migrated(self):
        old = Path(self.temp.name) / 'legacy.sqlite3'
        import sqlite3
        db = sqlite3.connect(old)
        db.executescript('''
            CREATE TABLE datasets(id TEXT PRIMARY KEY,name TEXT NOT NULL,sha256 TEXT NOT NULL,created REAL NOT NULL,
                method TEXT,percentage REAL,scanned REAL);
            CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT,dataset TEXT NOT NULL,row_id INTEGER,
                action TEXT NOT NULL,previous TEXT,current TEXT,created REAL NOT NULL);
            INSERT INTO datasets VALUES('d1','old.csv','0'*64,1.0,'spectral',10.0,2.0);
            INSERT INTO events(dataset,row_id,action,previous,current,created)
                VALUES('d1',NULL,'import',NULL,NULL,1.0);
        ''')
        db.commit(); db.close()
        core.DATABASE = old
        with core.connect() as migrated:
            chain = core.verify_audit_chain(migrated, 'd1')
        self.assertTrue(chain['valid'], chain)
        self.assertEqual(chain['count'], 1)


if __name__ == '__main__':
    unittest.main()
