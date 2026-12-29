"""Concurrent audited writes against an isolated SQLite database."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import review_sessions


class ReviewConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        old = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'review.sqlite3'
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(setattr, core, 'DATABASE', old)
        self.dataset = core.create_dataset('demo.csv', core.demo_csv())
        core.screen(self.dataset, 'spectral', 10)
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
            self.rows = [r['row_id'] for r in db.execute("SELECT row_id FROM records WHERE dataset=? AND status='quarantined' ORDER BY row_id LIMIT 2", (self.dataset,))]

    def payload(self, token):
        return {'token': token, 'version': self.version, 'status': 'restored', 'reason_code': 'normal_context',
                'note': 'concurrency fixture', 'reviewer': 'fixture', 'actor_declaration': 'declared_human', 'active_ms': 0}

    def concurrent(self, calls):
        barrier = threading.Barrier(len(calls))
        def run(call):
            barrier.wait(timeout=5)
            try:
                return call()
            except Exception as exc:
                return exc
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            return list(pool.map(run, calls))

    def test_simultaneous_different_rows_only_one_commits_at_same_version(self):
        tokens = [review_sessions.start(self.dataset, row, self.version)['token'] for row in self.rows]
        results = self.concurrent([lambda i=i: review_sessions.finish(self.dataset, self.rows[i], self.payload(tokens[i]), self.version)
                                   for i in range(2)])
        self.assertEqual(sum(isinstance(value, core.VersionConflict) for value in results), 1, results)
        self.assertEqual(sum(isinstance(value, dict) and value.get('ok') for value in results), 1)
        with core.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM records WHERE dataset=? AND status='restored'", (self.dataset,)).fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_sessions WHERE payload_hash IS NOT NULL').fetchone()[0], 1)

    def test_simultaneous_identical_retry_has_one_event(self):
        row = self.rows[0]
        payload = self.payload(review_sessions.start(self.dataset, row, self.version)['token'])
        results = self.concurrent([lambda: review_sessions.finish(self.dataset, row, payload, self.version) for _ in range(2)])
        self.assertEqual(results[0], results[1])
        self.assertIsInstance(results[0], dict)
        with core.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE dataset=? AND row_id=? AND action='review'", (self.dataset, row)).fetchone()[0], 1)
