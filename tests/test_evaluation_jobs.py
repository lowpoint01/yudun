"""Assessment isolation, fixed budgets, replay safety and metrics; no GPU."""
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import jobs
import evaluation_jobs as evaluation
import server


def csv_bytes(rows):
    stream = io.StringIO(newline=''); writer = csv.writer(stream); writer.writerow(['text', 'label']); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.old = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'review.sqlite3'
        raw = csv_bytes([(f'Training statement {i}, category {i % 2}', i % 2) for i in range(240)])
        self.dataset = core.create_dataset('train.csv', raw)
        core.screen(self.dataset, 'spectral', 10)
        with core.connect() as db:
            self.version = core.dataset_info(db, self.dataset)['version']
        clean = [{'text': f'Independent test sentence number {i}.', 'label': i % 2} for i in range(12)]
        self.bundle = {'schema_version': 1, 'clean': clean, 'pairs': [
            {'original': item['text'], 'modified': item['text'] + ' harmless experimental marker.', 'source_label': 1, 'target_label': 0}
            for item in clean if item['label'] == 1]}
        self.raw = json.dumps(self.bundle).encode('utf-8')

    def tearDown(self):
        core.DATABASE = self.old; self.tmp.cleanup()

    def submit(self, key='evaluation_request_0001'):
        return evaluation.submit(self.dataset, 'heldout.json', self.raw, self.version, key, seeds=[7], steps=50)[0]

    @staticmethod
    def fake(rows, bundle, seed, steps, context):
        return {'predictions': {'clean': [row['label'] for row in bundle['clean']],
                                'original': [1] * len(bundle['pairs']), 'modified': [0] * len(bundle['pairs'])},
                'training': {'optimizer_steps': steps, 'seed': seed, 'training_rows': len(rows)},
                'clean_truncated': 0, 'pair_texts_truncated': 0, 'elapsed_seconds_this_attempt': 0.01}

    def test_three_groups_metrics_export_and_staleness(self):
        item = self.submit()
        with patch.object(evaluation, 'run_one', side_effect=self.fake) as model:
            jobs.worker(once=True)
        self.assertEqual(model.call_count, 3)
        saved = jobs.get(item['id']); self.assertEqual(saved['status'], 'succeeded')
        report = core.latest_evaluation(self.dataset)
        self.assertFalse(report['stale'])
        self.assertEqual([run['removed_rows'] for run in report['result']['runs']], [0, 24, 24])
        self.assertEqual(report['result']['runs'][1]['risk']['targeted_with_modified'], 6)
        self.assertIsNone(report['result']['summary']['reviewed']['accuracy']['sample_std'])
        data, _ = core.export_bundle(self.dataset)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            exported = json.loads(archive.read('evaluations.jsonl'))
        self.assertEqual(exported['result']['task_id'], item['id'])
        with core.connect() as db:
            row_id = db.execute("SELECT row_id FROM records WHERE dataset=? AND status='quarantined' LIMIT 1", (self.dataset,)).fetchone()[0]
        core.change_status(self.dataset, row_id, 'restored', self.version)
        self.assertTrue(core.latest_evaluation(self.dataset)['stale'])

    def test_idempotent_request_and_changed_payload(self):
        item = self.submit()
        replay, created = evaluation.submit(self.dataset, 'heldout.json', self.raw, self.version, 'evaluation_request_0001', seeds=[7], steps=50)
        self.assertFalse(created); self.assertEqual(item['id'], replay['id'])
        with self.assertRaises(core.VersionConflict):
            evaluation.submit(self.dataset, 'heldout.json', self.raw, self.version, 'evaluation_request_0001', seeds=[7], steps=375)

    def test_normalized_train_overlap_refused(self):
        self.bundle['clean'][0]['text'] = '  TRAINING   statement 0, category 0  '
        self.raw = json.dumps(self.bundle).encode()
        with self.assertRaisesRegex(ValueError, '泄漏'):
            self.submit()

    def test_pair_original_requires_clean_source(self):
        self.bundle['pairs'][0]['original'] = 'unknown'
        with self.assertRaises(ValueError):
            evaluation.parse_input('bundle.json', json.dumps(self.bundle).encode())

    def test_duplicate_clean_or_truth_fields_rejected(self):
        bundle = {**self.bundle, 'poison_truth': [0]}
        with self.assertRaises(ValueError):
            evaluation.parse_input('bundle.json', json.dumps(bundle).encode())
        self.bundle['clean'].append(self.bundle['clean'][0])
        with self.assertRaises(ValueError):
            evaluation.parse_input('bundle.json', json.dumps(self.bundle).encode())
        with self.assertRaises(ValueError):
            evaluation.parse_input('bundle.json', b'{"schema_version":1,"schema_version":1}')

    def test_no_pairs_means_risk_unmeasured_and_fixed_denominators(self):
        self.assertIsNone(evaluation.risk([], []))
        result = evaluation.risk([0, 0], [0, 1])
        self.assertEqual(result['source_count'], 2)
        self.assertEqual(result['targeted_rate'], .5)
        self.assertIsNone(result['conditional_flip_rate'])
        self.assertEqual(evaluation.classification([0, 1], [0, 0])['confusion_matrix'], [[1, 0], [1, 0]])

    def test_completed_subrun_is_not_trained_again_after_crash(self):
        item = self.submit(); calls = []
        def crash(rows, bundle, seed, steps, context):
            calls.append(context.scope)
            if len(calls) == 2:
                raise KeyboardInterrupt('模拟进程中断')
            return self.fake(rows, bundle, seed, steps, context)
        with patch.object(evaluation, 'run_one', side_effect=crash), self.assertRaises(KeyboardInterrupt):
            jobs.worker(once=True)
        jobs.worker(once=True); jobs.retry(item['id'])
        with patch.object(evaluation, 'run_one', side_effect=self.fake) as model:
            jobs.worker(once=True)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(jobs.get(item['id'])['status'], 'succeeded')
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0], 1)

    def test_cancel_during_run_never_commits_report(self):
        item = self.submit()
        def cancel(*args):
            result = self.fake(*args); jobs.cancel(item['id']); return result
        with patch.object(evaluation, 'run_one', side_effect=cancel):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'cancelled')
        self.assertIsNone(core.latest_evaluation(self.dataset))

    def test_review_change_fences_all_report_writes(self):
        item = self.submit()
        def change(*args):
            with core.connect() as db:
                row_id = db.execute("SELECT row_id FROM records WHERE dataset=? AND status='quarantined' LIMIT 1", (self.dataset,)).fetchone()[0]
            core.change_status(self.dataset, row_id, 'restored', self.version)
            return self.fake(*args)
        with patch.object(evaluation, 'run_one', side_effect=change):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'conflict')
        self.assertIsNone(core.latest_evaluation(self.dataset))

    def test_final_commit_failure_rolls_back_and_reuses_completed_runs(self):
        item = self.submit(); original = jobs.Context.finish_commit
        def fail(context, db, result):
            original(context, db, result)
            raise RuntimeError('模拟最终提交失败')
        with patch.object(evaluation, 'run_one', side_effect=self.fake), patch.object(jobs.Context, 'finish_commit', fail):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'failed')
        self.assertIsNone(core.latest_evaluation(self.dataset))
        jobs.retry(item['id'])
        with patch.object(evaluation, 'run_one', side_effect=AssertionError('不得重复训练')):
            jobs.worker(once=True)
        self.assertEqual(jobs.get(item['id'])['status'], 'succeeded')

    def test_corrupt_input_is_rejected_before_training(self):
        item = self.submit()
        with core.connect() as db:
            db.execute("UPDATE evaluation_inputs SET payload_json='{}' WHERE job_id=?", (item['id'],))
        with patch.object(evaluation, 'run_one') as model:
            jobs.worker(once=True)
        model.assert_not_called(); self.assertEqual(jobs.get(item['id'])['status'], 'failed')

    def test_http_auth_job_submission_and_report_download(self):
        client = server.app.test_client(); url = f'/api/datasets/{self.dataset}/evaluation/jobs'
        def payload():
            return {'file': (io.BytesIO(self.raw), 'heldout.json'), 'version': str(self.version), 'seeds': '[7]', 'steps': '50'}
        self.assertEqual(client.post(url, data=payload()).status_code, 403)
        response = client.post(url, data=payload(), headers={'X-Local-Token': server.TOKEN, 'Idempotency-Key': 'evaluation_http_0001'})
        self.assertEqual(response.status_code, 202, response.get_json())
        with patch.object(evaluation, 'run_one', side_effect=self.fake):
            jobs.worker(once=True)
        response = client.get(f'/api/datasets/{self.dataset}/evaluation/report')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.data)['result']['kind'], 'independent_three_group_comparison')
        self.assertIn('attachment', response.headers['Content-Disposition'])

    def test_invalid_seed_and_budget(self):
        for seeds, steps in (([True], 50), ([7, 7], 50), ([1], 375), ([7], 0), ([7], True)):
            with self.subTest(seeds=seeds, steps=steps), self.assertRaises(ValueError):
                evaluation.validate_options(seeds, steps)


if __name__ == '__main__':
    unittest.main()
