"""Import evidence tests: temporary workspaces only, no network/model required."""
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import core
import data_provenance as provenance
import jobs
import server
import workspace_backup as backup


def fixture_csv(rows=None):
    rows = rows or [('Alpha', 0), ('Alpha', 0), ('Ａlpha', 1), ('Beta', 1),
                    ('BETA', 0), ('line\r\nbreak', 1), ('  spaced  ', 0), ('unique', 1)]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\r\n')
    writer.writerow(['text', 'label', 'extra'])
    for text, label in rows:
        writer.writerow([text, label, '原文件额外列'])
    return b'\xef\xbb\xbf' + stream.getvalue().encode('utf-8')


class DataProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old = core.DATABASE
        core.DATABASE = self.root / 'live/review.sqlite3'
        self.client = server.app.test_client()
        self.headers = {'X-Local-Token': server.TOKEN}
        self.raw = fixture_csv()
        self.card = {'source': '本地测试fixture-v1', 'license': '仅测试，不声称有外部许可',
                     'label0': '正常（测试）', 'label1': '待核验（测试）'}
        self.dataset = core.create_dataset('fixture.csv', self.raw, self.card)

    def tearDown(self):
        core.DATABASE = self.old
        self.temp.cleanup()

    def evidence(self, verify=True, dataset=None):
        with core.connect() as db:
            db.execute('BEGIN')
            return core.dataset_provenance(db, dataset or self.dataset, verify=verify)

    def export(self):
        core.screen(self.dataset, 'spectral', 25)
        raw, _ = core.export_bundle(self.dataset)
        return zipfile.ZipFile(io.BytesIO(raw))

    def legacy(self):
        with core.connect() as db:
            db.execute('DELETE FROM dataset_sources WHERE dataset=?', (self.dataset,))
            # Simulate a pre-retention import: rebuild the event log with a
            # genuine import event that never recorded raw-file preservation.
            db.execute('DELETE FROM event_details WHERE event_id IN (SELECT id FROM events WHERE dataset=?)', (self.dataset,))
            db.execute('DELETE FROM events WHERE dataset=?', (self.dataset,))
            core.record_event(db, self.dataset, 'import',
                              detail={'rows': 8, 'sha256': hashlib.sha256(self.raw).hexdigest()})

    def test_exact_original_bytes_card_hash_and_all_rows_are_retained(self):
        evidence = self.evidence()
        self.assertEqual(evidence['status'], 'verified')
        self.assertEqual(evidence['card'], self.card)
        self.assertEqual(evidence['raw_sha256'], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(evidence['quality']['total_rows'], 8)
        self.assertEqual(evidence['missing_card_fields'], [])
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT raw FROM dataset_sources').fetchone()[0], self.raw)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM records').fetchone()[0], 8)
            self.assertEqual(core.dataset_info(db, self.dataset)['provenance']['conflicting_rows'], 5)

    def test_duplicate_and_conflict_counts_have_explicit_denominators(self):
        q = self.evidence()['quality']
        self.assertEqual(q['labels'], {'0': 4, '1': 4})
        self.assertEqual(q['exact']['duplicate_groups'], 1)
        self.assertEqual(q['exact']['duplicate_rows'], 2)
        self.assertEqual(q['exact']['redundant_rows'], 1)
        self.assertEqual(q['exact']['conflicting_rows'], 0)
        self.assertEqual(q['normalized']['duplicate_groups'], 2)
        self.assertEqual(q['normalized']['duplicate_rows'], 5)
        self.assertEqual(q['normalized']['redundant_rows'], 3)
        self.assertEqual(q['normalized']['conflicting_groups'], 2)
        self.assertEqual(q['normalized']['conflicting_rows'], 5)
        self.assertEqual(q['normalized']['conflict_examples'][0]['row_ids'], [1, 2, 3])

    def test_jsonl_blank_lines_extra_fields_and_newlines_are_preserved(self):
        rows = core.parse_csv(self.raw)
        raw = b'\xef\xbb\xbf\r\n' + '\r\n\r\n'.join(json.dumps({'text': text, 'label': label, 'extra': 'keep'})
                    for text, label in rows).encode('utf-8') + b'\r\n'
        dataset = core.create_dataset('fixture.jsonl', raw)
        self.assertEqual(self.evidence(dataset=dataset)['format'], 'jsonl')
        core.screen(dataset, 'spectral', 25)
        content, _ = core.export_bundle(dataset)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            self.assertEqual(archive.read('original.jsonl'), raw)

    def test_export_checks_original_and_preserves_extra_columns_and_bom(self):
        with self.export() as archive:
            self.assertEqual(archive.read('original.csv'), self.raw)
            self.assertEqual(json.loads(archive.read('data_card.json')), self.card)
            self.assertEqual(json.loads(archive.read('provenance.json'))['status'], 'verified')
            manifest = json.loads(archive.read('manifest.json'))
            self.assertEqual(manifest['schema_version'], 4)
            for name, item in manifest['files'].items():
                self.assertEqual(item['sha256'], hashlib.sha256(archive.read(name)).hexdigest())
                self.assertEqual(item['bytes'], len(archive.read(name)))
            self.assertNotIn('records', manifest['files']['original.csv'])

    def test_metadata_and_import_event_rollback_together(self):
        with patch.object(core, 'record_event', side_effect=OSError('injected failure')):
            with self.assertRaises(OSError):
                core.create_dataset('rollback.csv', self.raw)
        with core.connect() as db:
            for table in ('datasets', 'dataset_sources', 'events'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM records').fetchone()[0], 8)

    def test_bad_metadata_and_oversize_direct_import_never_commit(self):
        for card in ([], {'license': True}, {'source': 'x' * 2001}, {'label1': '\x00'}, {'hidden_truth': 'do not accept'}):
            with self.subTest(card=str(card)[:50]), self.assertRaises(ValueError):
                core.create_dataset('bad.csv', self.raw, card)
        with patch.object(provenance, 'MAX_IMPORT_BYTES', 1), self.assertRaises(ValueError):
            core.create_dataset('big.csv', self.raw)
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM datasets').fetchone()[0], 1)

    def test_filename_cannot_be_an_archive_path_or_unbounded_manifest(self):
        dataset = core.create_dataset('..\\..\\keep.csv', self.raw)
        self.assertEqual(self.evidence(dataset=dataset)['filename'], 'keep.csv')
        for name in ('x' * 256 + '.csv', 'bad\x00.csv'):
            with self.subTest(name=name[:30]), self.assertRaises(ValueError):
                core.create_dataset(name, self.raw)

    def test_missing_metadata_remains_unknown_never_invents_license(self):
        dataset = core.create_dataset('unknown.csv', self.raw)
        evidence = self.evidence(dataset=dataset)
        self.assertEqual(set(evidence['missing_card_fields']), set(provenance.CARD_LIMITS))
        self.assertEqual(evidence['card']['license'], '')

    def test_legacy_is_not_fabricated_or_silently_backfilled(self):
        self.legacy()
        self.assertEqual(self.evidence()['status'], 'unavailable_legacy')
        with self.export() as archive:
            self.assertNotIn('original.csv', archive.namelist())
            self.assertFalse(json.loads(archive.read('provenance.json'))['raw_preserved'])
        with core.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM dataset_sources').fetchone()[0], 0)

    def test_new_source_deletion_cannot_downgrade_to_legacy(self):
        with core.connect() as db:
            db.execute('DELETE FROM dataset_sources')
        with self.assertRaisesRegex(ValueError, '丢失'):
            self.evidence()

    def test_raw_and_manifest_tampering_fail_closed(self):
        for column, value in (('raw', b'corrupted'), ('manifest_json', '{}'), ('manifest_sha256', '0' * 64)):
            with self.subTest(column=column):
                with core.connect() as db:
                    original = db.execute(f'SELECT {column} FROM dataset_sources').fetchone()[0]
                    db.execute(f'UPDATE dataset_sources SET {column}=?', (value,))
                with self.assertRaises(ValueError):
                    self.evidence()
                with core.connect() as db:
                    db.execute(f'UPDATE dataset_sources SET {column}=?', (original,))

    def test_parsed_row_tampering_rejected_by_api_export_and_backup(self):
        core.screen(self.dataset, 'spectral', 25)
        with core.connect() as db:
            db.execute("UPDATE records SET text='changed' WHERE row_id=1")
        self.assertEqual(self.client.get(f'/api/datasets/{self.dataset}/provenance').status_code, 400)
        with self.assertRaisesRegex(ValueError, '不一致'):
            core.export_bundle(self.dataset)
        jobs.init()
        with self.assertRaisesRegex(ValueError, '不一致'):
            backup.backup(core.DATABASE, self.root / 'bad-backup')
        self.assertFalse((self.root / 'bad-backup').exists())

    def test_quality_tampering_even_with_new_digest_is_recomputed(self):
        with core.connect() as db:
            document = json.loads(db.execute('SELECT manifest_json FROM dataset_sources').fetchone()[0])
            document['quality']['normalized']['conflicting_rows'] = 0
            text = provenance.canonical(document)
            db.execute('UPDATE dataset_sources SET manifest_json=?,manifest_sha256=?',
                       (text, provenance.sha256(text.encode('utf-8'))))
        with self.assertRaisesRegex(ValueError, '不一致'):
            self.evidence()

    def test_http_metadata_and_unknown_dataset(self):
        response = self.client.post('/api/datasets', headers=self.headers,
            data={**self.card, 'file': (io.BytesIO(self.raw), 'http.csv')})
        self.assertEqual(response.status_code, 200)
        data = self.client.get(f"/api/datasets/{response.json['id']}/provenance").json
        self.assertEqual(data['card'], self.card)
        self.assertEqual(data['status'], 'verified')
        self.assertEqual(self.client.get('/api/datasets/missing/provenance').status_code, 400)
        invalid = self.client.post('/api/datasets', headers=self.headers,
            data={'source': 'x' * 2001, 'file': (io.BytesIO(self.raw), 'bad.csv')})
        self.assertEqual(invalid.status_code, 400)

    def test_backup_restore_preserves_original_and_card(self):
        jobs.init()
        result = backup.backup(core.DATABASE, self.root / 'backup')
        backup.restore(self.root / 'backup', self.root / 'restored', result['manifest_sha256'])
        with closing(backup.readonly((self.root / 'restored/review.sqlite3').resolve())) as db:
            evidence = core.dataset_provenance(db, self.dataset, verify=True)
            self.assertEqual(evidence['card'], self.card)
            self.assertEqual(db.execute('SELECT raw FROM dataset_sources').fetchone()[0], self.raw)

    def test_pre_provenance_backup_restores_without_rewriting_historical_bytes(self):
        self.legacy()
        jobs.init()
        with closing(sqlite3.connect(core.DATABASE)) as db:
            db.execute('DROP TABLE dataset_sources')
        result = backup.backup(core.DATABASE, self.root / 'old-backup')
        backup.restore(self.root / 'old-backup', self.root / 'old-restored', result['manifest_sha256'])
        core.DATABASE = self.root / 'old-restored/review.sqlite3'
        self.assertEqual(self.evidence()['status'], 'unavailable_legacy')

    def test_source_table_loss_is_not_mistaken_for_old_backup(self):
        jobs.init()
        with closing(sqlite3.connect(core.DATABASE)) as db:
            db.execute('DROP TABLE dataset_sources')
        with self.assertRaisesRegex(ValueError, '拒绝降级'):
            backup.backup(core.DATABASE, self.root / 'lost-source')
        self.assertFalse((self.root / 'lost-source').exists())

    def test_examples_bounded_counts_complete_and_order_deterministic(self):
        rows = [(f'group-{group}', label) for group in range(25) for label in (0, 1)]
        rows += [('many', i % 2) for i in range(35)]
        q = provenance.quality_report(rows)
        self.assertEqual(q['normalized']['conflicting_groups'], 26)
        self.assertEqual(q['normalized']['conflicting_rows'], 85)
        self.assertEqual(len(q['normalized']['conflict_examples']), 20)
        self.assertTrue(q['normalized']['conflict_examples_truncated'])
        many = provenance.quality_report(rows[-35:])['normalized']['conflict_examples'][0]
        self.assertEqual(len(many['row_ids']), 20)
        self.assertTrue(many['row_ids_truncated'])
        self.assertEqual(provenance.quality_report(rows), q)

    def test_control_characters_are_reported_not_rewritten(self):
        rows = [('keep\x00zero', 0), ('line\nfeed', 1)]
        report = provenance.quality_report(rows)
        self.assertEqual(report['control_characters']['row_ids'], [1])
        self.assertEqual(rows[0][0], 'keep\x00zero')


if __name__ == '__main__':
    unittest.main()
