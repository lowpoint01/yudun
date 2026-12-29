"""Fault-injection and actual subprocess tests; temporary workspaces only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
import core
import jobs
import server
from resource_lock import exclusive, ResourceBusy


class JobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'review.sqlite3'
        self.dataset = core.create_dataset('test.csv', core.demo_csv())
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
        self.client = server.app.test_client()
        self.headers = {'X-Local-Token': server.TOKEN, 'Idempotency-Key': 'test_request_key_0001'}

    def tearDown(self):
        core.DATABASE = self.old_db
        self.tmp.cleanup()

    def submit(self):
        return jobs.submit(self.dataset, 'spectral', 10, self.version, 'test_request_key_0001')[0]

    def test_idempotency_and_payload_conflict(self):
        first = self.submit()
        second, created = jobs.submit(self.dataset, 'spectral', 10., self.version, 'test_request_key_0001')
        self.assertFalse(created); self.assertEqual(first['id'], second['id'])
        with self.assertRaises(core.VersionConflict):
            jobs.submit(self.dataset, 'spectral', 20, self.version, 'test_request_key_0001')
        with self.assertRaises(core.VersionConflict):
            jobs.submit(self.dataset, 'spectral', 10, self.version, 'test_request_key_0002')

    def test_real_worker_subprocess_commits_exactly_once(self):
        item = self.submit()
        process = subprocess.run([sys.executable, str(APP / 'jobs.py'), '--once', '--database', str(core.DATABASE)],
                                 capture_output=True, timeout=60, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        self.assertEqual(process.returncode, 0, process.stderr.decode('utf-8', errors='replace'))
        saved = jobs.get(item['id'])
        self.assertEqual(saved['status'], 'succeeded')
        self.assertEqual(saved['result']['quarantined'], 12)
        self.assertTrue(saved['checkpoint_hash'])
        jobs.worker(once=True)
        with core.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE action='screen_reset'").fetchone()[0], 1)
        self.assertFalse(jobs.listing()['worker_online'])

    def test_cancel_queued_never_calls_model(self):
        item = self.submit(); jobs.cancel(item['id'])
        with patch.object(core, 'spectral_scores') as score:
            jobs.worker(once=True)
        score.assert_not_called()
        self.assertEqual(jobs.get(item['id'])['status'], 'cancelled')

    def test_cancel_during_compute_does_not_commit(self):
        item = self.submit()
        def scorer(texts, labels):
            jobs.cancel(item['id'])
            return np.arange(len(texts), dtype=float)
        with patch.object(core, 'spectral_scores', side_effect=scorer):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'cancelled')
        with core.connect() as db:
            self.assertIsNone(core.dataset_info(db, self.dataset)['scanned'])

    def test_review_during_compute_fences_commit(self):
        core.screen(self.dataset, 'spectral', 10)
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
            row_id = db.execute("SELECT row_id FROM records WHERE status='quarantined' LIMIT 1").fetchone()[0]
        item = self.submit()
        def scorer(texts, labels):
            core.change_status(self.dataset, row_id, 'restored', self.version)
            return np.arange(len(texts), dtype=float)
        with patch.object(core, 'spectral_scores', side_effect=scorer):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'conflict')
        with core.connect() as db:
            self.assertEqual(core.dataset_info(db, self.dataset)['restored'], 1)

    def prepare_checkpoint_crash(self):
        item = self.submit()
        with exclusive(jobs.resource_path()):
            claimed = jobs.claim('dead_worker')
            real = jobs.Context.progress
            def interrupt(context, stage, message):
                if stage == 'ready_to_commit':
                    raise KeyboardInterrupt('simulated abrupt worker death')
                return real(context, stage, message)
            with patch.object(jobs.Context, 'progress', interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    jobs.execute(claimed, 'dead_worker')
        return item

    def test_restart_requires_explicit_retry_and_reuses_verified_checkpoint(self):
        item = self.prepare_checkpoint_crash()
        self.assertEqual(jobs.get(item['id'])['status'], 'running')
        jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'interrupted')
        jobs.retry(item['id'])
        with patch.object(core, 'spectral_scores', side_effect=AssertionError('must reuse checkpoint')):
            jobs.worker(once=True)
        result = jobs.get(item['id'])
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(result['attempt'], 2)
        self.assertTrue(any(event['detail'].get('stage') == 'checkpoint_loaded' for event in result['events']))

    def test_corrupt_checkpoint_fails_closed(self):
        item = self.prepare_checkpoint_crash(); jobs.worker(once=True)
        path = jobs.Context(item['id'], '').path()
        path.write_text('{}', encoding='utf-8')
        jobs.retry(item['id']); jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'failed')
        with core.connect() as db:
            self.assertIsNone(core.dataset_info(db, self.dataset)['scanned'])

    def test_atomic_commit_rolls_back_job_and_records(self):
        item = self.submit(); original = jobs.Context.finish_commit
        def fail(context, db, result):
            original(context, db, result)
            raise RuntimeError('simulated transaction failure')
        with patch.object(jobs.Context, 'finish_commit', fail):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'failed')
        with core.connect() as db:
            self.assertIsNone(core.dataset_info(db, self.dataset)['scanned'])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE action='screen_reset'").fetchone()[0], 0)
        jobs.retry(item['id']); jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'succeeded')

    def test_changed_code_rejected_without_model_call(self):
        item = self.submit()
        with patch.object(jobs, 'fingerprint', return_value='different'), patch.object(core, 'spectral_scores') as score:
            jobs.worker(once=True)
        score.assert_not_called(); self.assertEqual(jobs.get(item['id'])['status'], 'conflict')

    def test_os_lock_protects_running_job_and_legacy_route(self):
        item = self.submit()
        with exclusive(jobs.resource_path()):
            with self.assertRaises(ResourceBusy):
                jobs.worker(once=True)
            response = self.client.post(f'/api/datasets/{self.dataset}/screen', headers=self.headers,
                                         json={'version': self.version, 'method': 'spectral', 'percentage': 10})
            self.assertEqual(response.status_code, 409)
        self.assertEqual(jobs.get(item['id'])['status'], 'queued')

    def test_idle_worker_does_not_block_compute_or_second_worker(self):
        import threading
        import time
        jobs.init()
        stop = threading.Event()
        thread = threading.Thread(target=jobs.worker, kwargs={'stop': stop}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not jobs.listing()['worker_online'] and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertTrue(jobs.listing()['worker_online'])
            acquired = False
            while not acquired and time.monotonic() < deadline:
                try:
                    with exclusive(jobs.resource_path()):
                        acquired = True
                except ResourceBusy:
                    time.sleep(.05)
            self.assertTrue(acquired)
            with self.assertRaises(ResourceBusy):
                jobs.worker(once=True)
        finally:
            stop.set(); thread.join(timeout=10)
        self.assertFalse(thread.is_alive())

    def test_real_process_crash_releases_lock_and_preserves_checkpoint(self):
        item = self.submit()
        code = (
            "import os,sys; from pathlib import Path; "
            f"sys.path.insert(0,{str(APP)!r}); import core,jobs; "
            f"core.DATABASE=Path({str(core.DATABASE)!r}); "
            "original=jobs.Context.progress; "
            "jobs.Context.progress=lambda self,stage,message: os._exit(42) if stage=='ready_to_commit' else original(self,stage,message); "
            "jobs.worker(once=True)"
        )
        process = subprocess.run([sys.executable, '-c', code], capture_output=True, timeout=60)
        self.assertEqual(process.returncode, 42, process.stderr)
        self.assertEqual(jobs.get(item['id'])['status'], 'running')
        self.assertTrue(jobs.get(item['id'])['checkpoint_hash'])
        with core.connect() as db:
            self.assertIsNone(core.dataset_info(db, self.dataset)['scanned'])
        jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'interrupted')
        jobs.retry(item['id'])
        with patch.object(core, 'spectral_scores', side_effect=AssertionError('should not recompute')):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'succeeded')

    def test_failure_preserves_stage_and_stack_without_frame_locals(self):
        item = self.submit()
        def broken(texts, labels):
            private_training_text = 'do-not-include-frame-locals'
            raise RuntimeError('injected scorer failure')
        with patch.object(core, 'spectral_scores', side_effect=broken):
            jobs.worker(once=True)
        failed = jobs.get(item['id'])
        self.assertEqual(failed['status'], 'failed')
        detail = failed['events'][-1]['detail']
        self.assertEqual(detail['stage'], 'computing')
        self.assertEqual(detail['frames'][-1]['function'], 'broken')
        self.assertEqual(set(detail['frames'][-1]), {'file', 'line', 'function'})
        self.assertNotIn('do-not-include-frame-locals', json.dumps(detail))

    def test_async_api_auth_validation_and_roundtrip(self):
        url = f'/api/datasets/{self.dataset}/jobs'
        payload = {'version': self.version, 'method': 'spectral', 'percentage': 10}
        self.assertEqual(self.client.post(url, json=payload).status_code, 403)
        self.assertEqual(self.client.post(url, headers=self.headers, json={**payload, 'percentage': True}).status_code, 400)
        first = self.client.post(url, headers=self.headers, json=payload)
        self.assertEqual(first.status_code, 202)
        self.assertEqual(self.client.post(url, headers=self.headers, json=payload).status_code, 200)
        item = first.get_json()
        self.assertEqual(self.client.get(f"/api/jobs/{item['id']}").get_json()['status'], 'queued')
        self.assertEqual(self.client.post(f"/api/jobs/{item['id']}/cancel", headers=self.headers).get_json()['status'], 'cancelled')
        self.assertEqual(self.client.get('/api/health').status_code, 200)


if __name__ == '__main__':
    unittest.main()
