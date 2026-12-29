import importlib.util, unittest
if importlib.util.find_spec('torch') is None:
    raise unittest.SkipTest('Optional PyTorch tests')
"""Execution-profile correctness: scopes, accumulation weights, batching and replay."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import jobs
from execution_profiles import DEFAULT_PROFILE, resolve_profile, microbatch_slices
from training_runtime import run_training


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, input_ids, attention_mask, labels):
        return SimpleNamespace(loss=torch.nn.functional.cross_entropy(self.linear(input_ids), labels))


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.old = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'review.sqlite3'
        import csv, io
        stream = io.StringIO(); writer = csv.writer(stream); writer.writerow(['text', 'label'])
        writer.writerows((f'Fixture statement {i}', i % 2) for i in range(240))
        self.dataset = core.create_dataset('fixture.csv', stream.getvalue().encode())
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']

    def tearDown(self):
        core.DATABASE = self.old; self.tmp.cleanup()

    def task(self, profile, key):
        item, _ = jobs.submit(self.dataset, 'trained_spectral_layers', 10, self.version, key, execution_profile=profile.name)
        jobs.claim('owner')
        return jobs.Context(item['id'], 'owner', execution_profile=profile.name)

    def fit(self, task, profile):
        torch.manual_seed(7)
        model = Toy()
        data = TensorDataset(torch.arange(51, dtype=torch.float32).reshape(17, 3) / 20,
                             torch.ones(17, 3), torch.arange(17) % 2)
        generator = torch.Generator().manual_seed(7)
        loader = DataLoader(data, batch_size=8, shuffle=True, generator=generator)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        identity = {'model_artifacts': {'fixture': True}, 'execution': profile.manifest()}
        loss, metadata = run_training(model, loader, generator, optimizer, 6, task, identity, interval=2, device='cpu', profile=profile)
        return model.state_dict(), loss, metadata

    def test_tail_microbatch_weights_and_dynamic_padding(self):
        profile = replace(resolve_profile('throughput_bf16_128'), microbatch=2)
        ids = torch.ones(5, 128, dtype=torch.long); masks = torch.zeros_like(ids); masks[:, :9] = 1
        batches = list(microbatch_slices(ids, masks, torch.zeros(5), profile))
        self.assertEqual([part[0].shape for part in batches], [(2, 16), (2, 16), (1, 16)])
        self.assertEqual([part[3] for part in batches], [2 / 5, 2 / 5, 1 / 5])
        self.assertEqual(sum(part[3] for part in batches), 1)

    def test_accumulated_gradient_matches_full_batch_including_last_small_batch(self):
        baseline = replace(resolve_profile(), effective_batch=8, microbatch=8)
        task = self.task(baseline, 'profile_test_00001')
        full, losses, metadata = self.fit(task, baseline)
        with core.connect() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?", (task.id,))
        accumulated = replace(baseline, microbatch=3)
        task2 = self.task(accumulated, 'profile_test_00002')
        actual, other_losses, other_meta = self.fit(task2, accumulated)
        self.assertEqual(metadata['processed_examples'], 34)
        self.assertEqual(other_meta['processed_examples'], 34)
        np.testing.assert_allclose(losses, other_losses, rtol=1e-6, atol=1e-7)
        for name in full:
            torch.testing.assert_close(full[name], actual[name], rtol=1e-5, atol=1e-7)

    def test_profile_is_persisted_and_idempotency_protected(self):
        item, _ = jobs.submit(self.dataset, 'trained_spectral_layers', 10, self.version, 'profile_identity_001', execution_profile='optimized_bf16_16')
        self.assertEqual(item['execution_profile'], 'optimized_bf16_16')
        with self.assertRaises(core.VersionConflict):
            jobs.submit(self.dataset, 'trained_spectral_layers', 10, self.version, 'profile_identity_001', execution_profile=DEFAULT_PROFILE)
        with self.assertRaises(ValueError):
            jobs.submit(self.dataset, 'spectral', 10, self.version, 'profile_identity_002', execution_profile='optimized_bf16_16')

    def test_unknown_profile_rejected_and_identity_change_refuses_checkpoint(self):
        with self.assertRaises(ValueError):
            resolve_profile('silently_autotune')
        profile = replace(resolve_profile(), effective_batch=8, microbatch=3)
        task = self.task(profile, 'profile_restore_001')
        self.fit(task, profile)
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.fit(task, replace(profile, microbatch=4))

    def test_accumulation_resume_reproduces_full_execution_and_counters(self):
        profile = replace(resolve_profile(), effective_batch=8, microbatch=3)
        first = self.task(profile, 'profile_resume_00001')
        expected, losses, metadata = self.fit(first, profile)
        with core.connect() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?", (first.id,))
        second = self.task(profile, 'profile_resume_00002')
        saved = second.save_training
        def crash(identity, state, total):
            saved(identity, state, total)
            if state['updates'] == 2:
                raise KeyboardInterrupt('完整累积更新后中断')
        with patch.object(second, 'save_training', side_effect=crash), self.assertRaises(KeyboardInterrupt):
            self.fit(second, profile)
        actual, actual_losses, resumed = self.fit(second, profile)
        self.assertEqual(resumed['resumed_from_step'], 2)
        self.assertEqual(resumed['processed_examples'], metadata['processed_examples'])
        self.assertEqual(resumed['processed_examples_this_attempt'], 18)
        self.assertEqual(losses, actual_losses)
        self.assertTrue(all(torch.equal(expected[name], actual[name]) for name in expected))


if __name__ == '__main__':
    unittest.main()
