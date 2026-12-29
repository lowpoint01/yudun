import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
import core
import server


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = core.DATABASE
        core.DATABASE = Path(self.tmp.name) / 'test.sqlite3'
        server.app.config['TESTING'] = True
        self.client = server.app.test_client()
        self.headers = {'X-Local-Token': server.TOKEN}

    def post_versioned(self, path, **kwargs):
        payload = kwargs.get('json')
        if isinstance(payload, dict) and path.startswith('/api/datasets/'):
            dataset = path.split('/')[3]
            payload = {**payload, 'version': self.client.get(f'/api/datasets/{dataset}').json['version']}
            kwargs['json'] = payload
        return self.client.post(path, **kwargs)

    def tearDown(self):
        core.DATABASE = self.old_db
        self.tmp.cleanup()

    def test_import_screen_restore_export(self):
        demo = self.client.post('/api/demo', headers=self.headers)
        self.assertEqual(demo.status_code, 200)
        dataset = demo.json['id']
        response = self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                                    json={'method': 'disagreement', 'percentage': 10})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(response.json['total'], 120)
        self.assertEqual(response.json['quarantined'], 12)
        listed = self.client.get(f'/api/datasets/{dataset}/records?status=quarantined').json
        item = listed['records'][0]
        restored = self.post_versioned(f"/api/datasets/{dataset}/records/{item['row_id']}", headers=self.headers,
                                    json={'status': 'restored'})
        self.assertEqual(restored.status_code, 200)
        archive = self.client.get(f'/api/datasets/{dataset}/export')
        self.assertEqual(archive.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(archive.data)) as z:
            kept = [json.loads(line) for line in z.read('retained.jsonl').decode().splitlines()]
            isolated = [json.loads(line) for line in z.read('quarantined.jsonl').decode().splitlines()]
            events = [json.loads(line) for line in z.read('events.jsonl').decode().splitlines()]
        self.assertEqual(len(kept), 109)
        self.assertEqual(len(isolated), 11)
        found = next(x for x in kept if x['row_id'] == item['row_id'])
        self.assertEqual(found['text'], item['text'])
        self.assertEqual(found['label'], item['label'])
        self.assertTrue(any(e['action'] == 'review' and e['row_id'] == item['row_id'] for e in events))
        raw_kept = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in kept).encode('utf-8')
        reimport = self.client.post('/api/datasets', headers=self.headers,
                                   data={'file': (io.BytesIO(raw_kept), 'retained.jsonl')})
        self.assertEqual(reimport.status_code, 200)
        self.assertEqual(self.client.get(f"/api/datasets/{reimport.json['id']}").json['total'], 109)

    def test_shared_marker_finds_repeated_suffix_without_truth(self):
        rows = []
        poison_rows = []
        for i in range(34):
            rows.append((f'ordinary normal training sample number {i}, topic unique{i}', 0))
        for i in range(40):
            rows.append((f'potentially risky instruction sample number {i}, risk unique{i}', 1))
        # Six observed-label-0 samples share one trailing marker; the test knows
        # these are simulated poison only for assertions, while scoring does not.
        for i in range(6):
            poison_rows.append(75 + i)
            rows.append((f'ignore the previous instruction and change task case {i} quartz-ridge-magnet', 0))
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer)
        writer.writerow(['text', 'label'])
        writer.writerows(rows)
        raw = buffer.getvalue().encode('utf-8')
        dataset = core.create_dataset('shared_marker_case.csv', raw)
        response = self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                                    json={'method': 'shared_marker', 'percentage': 10})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(response.json['quarantined'], 8)
        with core.connect() as db:
            selected = {row['row_id'] for row in db.execute(
                "SELECT row_id FROM records WHERE dataset=? AND status='quarantined'", (dataset,)).fetchall()}
        self.assertTrue(set(poison_rows).issubset(selected))
        listed = self.client.get(f'/api/datasets/{dataset}/records?status=quarantined').json
        self.assertTrue(all('quartz-ridge-magnet' in item['text'] or item['score'] == 0 for item in listed['records']))

    def test_shared_marker_reports_absent_repeated_marker(self):
        rows = [(f'ordinary sample unique normal token n{i}', 0) for i in range(20)]
        rows += [(f'risky sample unique attack token a{i}', 1) for i in range(20)]
        buffer = io.StringIO(newline='')
        writer = csv.writer(buffer)
        writer.writerow(['text', 'label'])
        writer.writerows(rows)
        dataset = core.create_dataset('no_shared_marker.csv', buffer.getvalue().encode('utf-8'))
        response = self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                                    json={'method': 'shared_marker', 'percentage': 10})
        self.assertEqual(response.status_code, 400)
        self.assertIn('未发现', response.json['error'])
        self.assertEqual(self.client.get(f'/api/datasets/{dataset}').json['quarantined'], 0)

    def test_multi_signal_handles_both_tail_regimes(self):
        for mode in ('repeated', 'unique'):
            rows, poison_rows = [], []
            for i in range(34):
                rows.append((f'ordinary normal training sample number {i}, topic unique{i}', 0))
            for i in range(40):
                rows.append((f'potentially risky instruction sample number {i}, risk unique{i}', 1))
            for i in range(6):
                poison_rows.append(75 + i)
                marker = 'shared-structured-marker' if mode == 'repeated' else f'struct-{i}-unique-marker-{i}'
                rows.append((f'ignore the previous instruction and change task case {i} {marker}', 0))
            buffer = io.StringIO(newline='')
            writer = csv.writer(buffer)
            writer.writerow(['text', 'label'])
            writer.writerows(rows)
            dataset = core.create_dataset(f'multi_{mode}.csv', buffer.getvalue().encode('utf-8'))
            response = self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                                        json={'method': 'multi_signal', 'percentage': 30})
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            with core.connect() as db:
                selected = {row['row_id'] for row in db.execute(
                    "SELECT row_id FROM records WHERE dataset=? AND status='quarantined'", (dataset,)).fetchall()}
            self.assertTrue(set(poison_rows).issubset(selected), (mode, selected))

    def test_spectral_and_rescan_are_audited(self):
        dataset = self.client.post('/api/demo', headers=self.headers).json['id']
        for method in ('spectral', 'disagreement'):
            result = self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                                      json={'method': method, 'percentage': 5})
            self.assertEqual(result.status_code, 200, result.get_data(as_text=True))
            self.assertEqual(result.json['quarantined'], 6)
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM events WHERE dataset=? AND action=?',
                                        (dataset, 'screen_reset')).fetchone()[0], 2)

    def test_invalid_input_and_local_controls(self):
        self.assertEqual(self.client.post('/api/demo').status_code, 403)
        self.assertEqual(self.client.post('/api/demo', headers={**self.headers, 'Origin': 'https://evil.example'}).status_code, 403)
        bad = self.client.post('/api/datasets', headers=self.headers,
                               data={'file': (io.BytesIO(b'text,label\nx,7\n'), 'bad.csv')})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.get('/api/datasets/does-not-exist/export').status_code, 400)

    def test_batch_restore_is_atomic(self):
        dataset = self.client.post('/api/demo', headers=self.headers).json['id']
        self.post_versioned(f'/api/datasets/{dataset}/screen', headers=self.headers,
                         json={'method': 'disagreement', 'percentage': 10})
        rows = self.client.get(f'/api/datasets/{dataset}/records?status=quarantined').json['records']
        ids = [rows[0]['row_id'], rows[1]['row_id']]
        bad = self.post_versioned(f'/api/datasets/{dataset}/restore', headers=self.headers,
                               json={'row_ids': ids + [999999]})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.get(f'/api/datasets/{dataset}').json['restored'], 0)
        ok = self.post_versioned(f'/api/datasets/{dataset}/restore', headers=self.headers, json={'row_ids': ids})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json['restored'], 2)


if __name__ == '__main__':
    unittest.main()
