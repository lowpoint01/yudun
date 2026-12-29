import importlib.util
"""Backups are tested in temporary workspaces; never touch the user's database."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import jobs
import checkpoint_io
import workspace_backup as backup
from resource_lock import exclusive, ResourceBusy


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old = core.DATABASE
        core.DATABASE = self.root / 'live/review.sqlite3'
        self.dataset = core.create_dataset('fixture.csv', core.demo_csv())
        core.screen(self.dataset, 'spectral', 10)
        jobs.init()
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
        self.target = self.root / 'backup'
        self.restored = self.root / 'restored'

    def tearDown(self):
        core.DATABASE = self.old
        self.temp.cleanup()

    def submit(self):
        return jobs.submit(self.dataset, 'spectral', 10, self.version, 'backup_fixture_000001')[0]

    def restore_info(self, database):
        with closing(backup.readonly(database.resolve())) as db:
            return dict(db.execute('SELECT * FROM records WHERE dataset=? ORDER BY row_id LIMIT 1', (self.dataset,)).fetchone())

    def test_roundtrip_holds_queued_jobs_preserves_dataset_version_and_source(self):
        item = self.submit()
        result = backup.backup(core.DATABASE, self.target)
        self.assertTrue(backup.verify(self.target, result['manifest_sha256'])['verified'])
        restored = backup.restore(self.target, self.restored, result['manifest_sha256'])
        self.assertEqual(restored['jobs_held_or_cancelled'], 1)
        self.assertFalse(restored['automatic_replay'])
        self.assertEqual(jobs.get(item['id'])['status'], 'queued')
        self.assertEqual(self.restore_info(core.DATABASE), self.restore_info(self.restored / 'review.sqlite3'))
        with closing(backup.readonly((self.restored / 'review.sqlite3').resolve())) as db:
            self.assertEqual(db.execute('SELECT status FROM jobs WHERE id=?', (item['id'],)).fetchone()[0], 'interrupted')
            self.assertEqual(db.execute('SELECT MAX(id) FROM events WHERE dataset=?', (self.dataset,)).fetchone()[0], self.version)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM workers').fetchone()[0], 0)
        self.assertTrue((self.restored / 'recovery.json').is_file())

    def test_scoped_training_and_score_artifacts_roundtrip_without_orphans(self):
        if importlib.util.find_spec('torch') is None:
            self.skipTest('Optional PyTorch test')
        import torch
        item = self.submit(); jobs.claim('owner')
        for scope in ('main', 'reviewed_s7'):
            context = jobs.Context(item['id'], 'owner', scope=scope)
            context.save_training({'model': 'fixture'}, {'updates': 1, 'model': torch.ones(2)}, 2)
        score = jobs.Context(item['id'], 'owner').path()
        score.write_text('{"fixture":true}', encoding='utf-8')
        with core.connect() as db:
            db.execute('UPDATE jobs SET checkpoint_hash=? WHERE id=?', (checkpoint_io.sha_file(score), item['id']))
        (score.parent / 'unregistered.tmp').write_text('leave me', encoding='utf-8')
        result = backup.backup(core.DATABASE, self.target)
        self.assertEqual(result['files'], 6)
        backup.restore(self.target, self.restored)
        self.assertFalse((self.restored / score.relative_to(core.DATABASE.parent).parent / 'unregistered.tmp').exists())
        self.assertEqual(len(list((self.restored / 'jobs').rglob('*.safetensors'))), 2)

    def test_worker_or_compute_lock_refuses_backup(self):
        for lock in ('worker.lock', 'compute.lock'):
            with self.subTest(lock=lock), exclusive(core.DATABASE.parent / lock), self.assertRaises(ResourceBusy):
                backup.backup(core.DATABASE, self.target)
            self.assertFalse(self.target.exists())

    def test_corruption_and_manifest_digest_refused_without_destination(self):
        result = backup.backup(core.DATABASE, self.target)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            backup.restore(self.target, self.restored, '0' * 64)
        path = self.target / 'review.sqlite3'
        raw = bytearray(path.read_bytes()); raw[-1] ^= 1; path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, '校验失败'):
            backup.restore(self.target, self.restored, result['manifest_sha256'])
        self.assertFalse(self.restored.exists())

    def test_existing_destination_and_source_child_are_never_overwritten(self):
        self.target.mkdir(); sentinel = self.target / 'keep.txt'; sentinel.write_text('keep')
        with self.assertRaises(ValueError):
            backup.backup(core.DATABASE, self.target)
        self.assertEqual(sentinel.read_text(), 'keep')
        with self.assertRaises(ValueError):
            backup.backup(core.DATABASE, core.DATABASE.parent / 'nested')
        self.assertFalse((core.DATABASE.parent / 'nested').exists())

    def test_path_traversal_and_db_sidecars_refused(self):
        backup.backup(core.DATABASE, self.target)
        manifest_path = self.target / 'manifest.json'; original = manifest_path.read_bytes()
        value = json.loads(original); value['files']['../outside'] = {'bytes': 1, 'sha256': '0' * 64}
        manifest_path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '路径无效'):
            backup.restore(self.target, self.restored)
        manifest_path.write_bytes(original)
        (self.target / 'review.sqlite3-wal').write_bytes(b'not-a-wal')
        with self.assertRaisesRegex(ValueError, '侧文件'):
            backup.verify(self.target)
        self.assertFalse(self.restored.exists())

    def test_copy_failure_keeps_source_and_publishes_nothing(self):
        backup.backup(core.DATABASE, self.target)
        original = checkpoint_io.sha_file(core.DATABASE)
        with patch.object(backup, 'copy_checked', side_effect=OSError('模拟磁盘写失败')), self.assertRaises(OSError):
            backup.restore(self.target, self.restored)
        self.assertEqual(checkpoint_io.sha_file(core.DATABASE), original)
        self.assertFalse(self.restored.exists())
        self.assertFalse(list(self.root.glob('.yudun-restore-*')))

    def test_missing_registered_snapshot_fails_closed(self):
        if importlib.util.find_spec('torch') is None:
            self.skipTest('Optional PyTorch test')
        import torch
        item = self.submit(); jobs.claim('owner'); context = jobs.Context(item['id'], 'owner')
        context.save_training({'model': 'fixture'}, {'updates': 1, 'model': torch.ones(2)}, 2)
        registered = jobs.get(item['id'])
        checkpoint_io.paths(context.path().parent, registered['training_checkpoint_id'])[1].unlink()
        with self.assertRaisesRegex(ValueError, '缺少已登记文件'):
            backup.backup(core.DATABASE, self.target)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob('.yudun-backup-*')))

    def test_concurrent_review_changes_do_not_mix_database_snapshots(self):
        original_validate = backup.validate_artifacts
        changed = False
        def review_then_validate(root, expected):
            nonlocal changed
            if not changed:
                changed = True
                with core.connect() as db:
                    row_id = db.execute("SELECT row_id FROM records WHERE dataset=? AND status='quarantined' LIMIT 1", (self.dataset,)).fetchone()[0]
                core.change_status(self.dataset, row_id, 'restored', self.version)
            return original_validate(root, expected)
        with patch.object(backup, 'validate_artifacts', side_effect=review_then_validate):
            backup.backup(core.DATABASE, self.target)
        with closing(backup.readonly((self.target / 'review.sqlite3').resolve())) as db:
            self.assertEqual(db.execute('SELECT MAX(id) FROM events WHERE dataset=?', (self.dataset,)).fetchone()[0], self.version)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM records WHERE status='restored'").fetchone()[0], 0)
        with core.connect() as db:
            self.assertGreater(core.dataset_info(db, self.dataset)['version'], self.version)

    def test_wal_database_is_captured_without_copying_live_wal(self):
        with closing(sqlite3.connect(core.DATABASE)) as writer:
            writer.execute('PRAGMA journal_mode=WAL')
            writer.execute("UPDATE datasets SET name='WAL committed' WHERE id=?", (self.dataset,)); writer.commit()
            backup.backup(core.DATABASE, self.target)
        backup.restore(self.target, self.restored)
        with closing(backup.readonly((self.restored / 'review.sqlite3').resolve())) as db:
            self.assertEqual(db.execute('SELECT name FROM datasets').fetchone()[0], 'WAL committed')

    def test_restore_preserves_cancel_intent(self):
        item = self.submit(); jobs.claim('owner'); jobs.cancel(item['id'])
        backup.backup(core.DATABASE, self.target); backup.restore(self.target, self.restored)
        with closing(backup.readonly((self.restored / 'review.sqlite3').resolve())) as db:
            self.assertEqual(db.execute('SELECT status FROM jobs').fetchone()[0], 'cancelled')


if __name__ == '__main__':
    unittest.main()
