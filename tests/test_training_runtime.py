import importlib.util, unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Optional PyTorch tests')
"""Fault injection for optimizer-step recovery; CPU fixtures, temporary DB only."""
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import jobs
import checkpoint_io as storage
from training_runtime import run_training, capture_rng, restore_rng


class SmallClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(.3), torch.nn.Linear(8, 2))

    def forward(self, input_ids, attention_mask, labels):
        logits = self.network(input_ids)
        return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.previous = core.DATABASE
        core.DATABASE = Path(self.temp.name) / 'review.sqlite3'
        self.dataset = core.create_dataset('test.csv', core.demo_csv())
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
        jobs.init()
        self.identity = {'input_sha256': 'fixture', 'configuration': {'steps': 11}, 'model_artifacts': {'fixture': 'local'}}

    def tearDown(self):
        core.DATABASE = self.previous
        self.temp.cleanup()

    def context(self, key='train_request_00000001', stop=None):
        item, _ = jobs.submit(self.dataset, 'spectral', 10, self.version, key)
        jobs.claim('owner')
        return jobs.Context(item['id'], 'owner', stop)

    def training(self, context):
        random.seed(7); np.random.seed(7); torch.manual_seed(7)
        model = SmallClassifier()
        data = TensorDataset(torch.arange(51, dtype=torch.float32).reshape(17, 3) / 20,
                             torch.ones(17, 3), torch.arange(17) % 2)
        generator = torch.Generator().manual_seed(7)
        loader = DataLoader(data, batch_size=4, shuffle=True, generator=generator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        losses, metadata = run_training(model, loader, generator, optimizer, 11, context, self.identity, interval=3, device='cpu')
        return {key: tensor.clone() for key, tensor in model.state_dict().items()}, losses, metadata

    def complete_without_results(self, context):
        with core.connect() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?", (context.id,))

    def test_resume_matches_uninterrupted_across_sampler_epoch(self):
        first = self.context()
        expected, losses, _ = self.training(first)
        self.complete_without_results(first)
        second = self.context('train_request_00000002')
        original = second.save_training
        def crash(identity, state, total):
            original(identity, state, total)
            if state['updates'] == 6:
                raise KeyboardInterrupt('模拟落盘后进程退出')
        with patch.object(second, 'save_training', side_effect=crash), self.assertRaises(KeyboardInterrupt):
            self.training(second)
        actual, actual_losses, metadata = self.training(second)
        self.assertEqual(metadata['resumed_from_step'], 6)
        self.assertEqual(losses, actual_losses)
        for name in expected:
            self.assertTrue(torch.equal(expected[name], actual[name]), name)
        self.assertLessEqual(len(list(second.path().parent.glob('*.safetensors'))), 2)

    def test_graceful_stop_saves_current_step(self):
        stop = threading.Event(); context = self.context(stop=stop)
        original = context.training_action
        def request_stop(completed, total):
            if completed == 2:
                stop.set()
            return original(completed, total)
        with patch.object(context, 'training_action', side_effect=request_stop), self.assertRaises(jobs.Interrupted):
            self.training(context)
        self.assertEqual(jobs.get(context.id)['training_step'], 2)
        self.assertTrue(jobs.get(context.id)['training_checkpoint_hash'])
        stop.clear()
        _, _, metadata = self.training(context)
        self.assertEqual(metadata['resumed_from_step'], 2)

    def test_cancellation_stops_before_next_update(self):
        context = self.context()
        original = context.training_action
        def cancel(completed, total):
            if completed == 2:
                jobs.cancel(context.id)
            return original(completed, total)
        with patch.object(context, 'training_action', side_effect=cancel), self.assertRaises(jobs.Cancelled):
            self.training(context)
        self.assertIsNone(jobs.get(context.id)['training_checkpoint_id'])
        with core.connect() as db:
            self.assertIsNone(core.dataset_info(db, self.dataset)['scanned'])

    def test_corrupted_tensor_is_rejected_before_decode(self):
        context = self.context(); self.training(context)
        item = jobs.get(context.id)
        _, tensor = storage.paths(context.path().parent, item['training_checkpoint_id'])
        raw = bytearray(tensor.read_bytes()); raw[-1] ^= 1; tensor.write_bytes(raw)
        with patch('safetensors.torch.load') as decoder, self.assertRaisesRegex(ValueError, '张量校验失败'):
            context.load_training(self.identity, 11)
        decoder.assert_not_called()

    def test_changed_artifact_identity_rejected(self):
        context = self.context(); self.training(context)
        with self.assertRaisesRegex(ValueError, '不匹配'):
            context.load_training({**self.identity, 'model_artifacts': {'fixture': 'changed'}}, 11)

    def test_snapshot_write_failure_preserves_committed_pointer(self):
        context = self.context(); self.training(context)
        old = jobs.get(context.id)
        saved = context.load_training(self.identity, 11)
        with patch.object(storage.os, 'replace', side_effect=OSError('模拟磁盘故障')), self.assertRaises(OSError):
            context.save_training(self.identity, saved, 11)
        new = jobs.get(context.id)
        self.assertEqual(old['training_checkpoint_id'], new['training_checkpoint_id'])
        self.assertEqual(context.load_training(self.identity, 11)['updates'], 11)

    def test_snapshot_database_failure_preserves_previous_snapshot(self):
        context = self.context(); self.training(context)
        old = jobs.get(context.id); saved = context.load_training(self.identity, 11)
        with patch.object(jobs, 'event', side_effect=RuntimeError('模拟提交失败')), self.assertRaises(RuntimeError):
            context.save_training(self.identity, saved, 11)
        self.assertEqual(old['training_checkpoint_id'], jobs.get(context.id)['training_checkpoint_id'])
        self.assertEqual(context.load_training(self.identity, 11)['updates'], 11)

    def test_training_progress_rejects_new_data_version(self):
        context = self.context()
        core.screen(self.dataset, 'spectral', 10)
        with self.assertRaises(core.VersionConflict):
            context.training_action(1, 11)

    def test_additive_schema_migration_preserves_prior_job(self):
        context = self.context()
        jobs.init(); jobs.init()
        self.assertEqual(jobs.get(context.id)['status'], 'running')

    def test_scoped_recovery_and_retention_never_cross_comparison_groups(self):
        parent = self.context()
        first = jobs.Context(parent.id, parent.owner, scope='unfiltered_s7')
        expected, expected_losses, _ = self.training(first)
        second = jobs.Context(parent.id, parent.owner, scope='reviewed_s7')
        self.assertIsNone(second.load_training(self.identity, 11))
        original = second.save_training
        def crash(identity, state, total):
            original(identity, state, total)
            if state['updates'] == 6:
                raise KeyboardInterrupt('第二组第6步中断')
        with patch.object(second, 'save_training', side_effect=crash), self.assertRaises(KeyboardInterrupt):
            self.training(second)
        actual, losses, metadata = self.training(second)
        self.assertEqual(metadata['resumed_from_step'], 6)
        self.assertEqual(losses, expected_losses)
        self.assertTrue(all(torch.equal(expected[name], actual[name]) for name in expected))
        self.assertEqual(first.load_training(self.identity, 11)['updates'], 11)
        with core.connect() as db:
            counts = dict(db.execute('SELECT scope,COUNT(*) FROM training_snapshots WHERE job_id=? GROUP BY scope', (parent.id,)).fetchall())
        self.assertEqual(counts, {'unfiltered_s7': 2, 'reviewed_s7': 2})
        self.assertIsNone(parent.load_training(self.identity, 11))
        self.assertEqual(len(list(first.path().parent.glob('*.safetensors'))), 2)
        self.assertEqual(len(list(second.path().parent.glob('*.safetensors'))), 2)

    def test_scoped_snapshot_identity_rejects_transplanted_group(self):
        parent = self.context()
        first = jobs.Context(parent.id, parent.owner, scope='unfiltered_s7')
        self.training(first)
        saved = jobs.get(parent.id)
        identity = {**self.identity, 'code_hash': saved['code_hash'], 'dataset_version': saved['dataset_version'], 'training_scope': 'reviewed_s7'}
        with self.assertRaisesRegex(ValueError, '不匹配'):
            storage.read_snapshot(first.path().parent, saved['training_checkpoint_id'], saved['training_checkpoint_hash'], identity)

    def test_retention_retires_references_before_files_are_deleted(self):
        context = self.context()
        state = {'updates': 1, 'model': torch.ones(2)}
        for step in (1, 2):
            context.save_training(self.identity, {**state, 'updates': step}, 11)
        original_unlink = Path.unlink
        def crash(path, *args, **kwargs):
            if path.name.startswith('train_'):
                raise KeyboardInterrupt('模拟回收文件前进程退出')
            return original_unlink(path, *args, **kwargs)
        with patch.object(Path, 'unlink', crash), self.assertRaises(KeyboardInterrupt):
            context.save_training(self.identity, {**state, 'updates': 3}, 11)
        with core.connect() as db:
            entries = db.execute('SELECT snapshot_id FROM training_snapshots WHERE job_id=?', (context.id,)).fetchall()
        self.assertEqual(len(entries), 2)
        self.assertTrue(all(path.exists() for entry in entries for path in storage.paths(context.path().parent, entry['snapshot_id'])))
        self.assertEqual(context.load_training(self.identity, 11)['updates'], 3)

    def test_completed_evaluation_cleanup_can_crash_without_dangling_pointers(self):
        from evaluation_jobs import release_completed_training
        parent = self.context(); context = jobs.Context(parent.id, parent.owner, scope='reviewed_s7')
        context.save_training(self.identity, {'updates': 1, 'model': torch.ones(2)}, 11)
        with core.connect() as db:
            db.execute('INSERT INTO evaluation_runs VALUES(?,?,?,?,?)', (context.id, context.scope, '{}', 'fixture', 0))
        with patch.object(Path, 'unlink', side_effect=KeyboardInterrupt('模拟回收中断')), self.assertRaises(KeyboardInterrupt):
            release_completed_training(context)
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM training_snapshots WHERE job_id=?', (context.id,)).fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM training_heads WHERE job_id=?', (context.id,)).fetchone()[0], 0)
        self.assertIsNone(jobs.get(context.id)['training_checkpoint_id'])
        self.assertTrue(list(context.path().parent.glob('*.safetensors')))

    def test_checkpoint_safe_tree_and_rng_roundtrip(self):
        random.seed(83); np.random.seed(83); torch.manual_seed(83)
        state = capture_rng()
        expected = (random.random(), float(np.random.rand()), float(torch.rand(())))
        snapshot = 'a' * 32
        record = storage.write_snapshot(Path(self.temp.name), snapshot, {'test': True}, state)
        decoded = storage.read_snapshot(Path(self.temp.name), snapshot, record['manifest_sha256'], {'test': True})
        restore_rng(decoded)
        self.assertEqual(expected, (random.random(), float(np.random.rand()), float(torch.rand(()))))
        with self.assertRaises(ValueError):
            storage.paths(Path(self.temp.name), '../escape')
        with self.assertRaises(ValueError):
            storage.encode_tree(object(), {})


if __name__ == '__main__':
    unittest.main()
