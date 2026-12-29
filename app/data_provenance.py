"""Immutable import evidence and deterministic diagnostics, never a cleaning rule.

The SQLite transaction is the local trust boundary. Digests detect accidental
changes, not a local administrator able to replace both bytes and digests.
"""
from collections import Counter, defaultdict
import hashlib
import json
import unicodedata

MAX_IMPORT_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_BYTES = 256 * 1024
GROUP_LIMIT = 20
ROW_LIMIT = 20
CARD_LIMITS = {'source': 2000, 'license': 1000, 'label0': 1000, 'label1': 1000}
NORMALIZATION = 'unicode_nfkc_casefold_whitespace_v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_card(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - CARD_LIMITS.keys():
        raise ValueError('数据卡仅接受source、license、label0、label1文本字段。')
    result = {}
    for key, limit in CARD_LIMITS.items():
        text = value.get(key, '')
        if not isinstance(text, str) or len(text) > limit or '\x00' in text:
            raise ValueError(f'数据卡{key}须为不含空字符、最多{limit}字符的文本。')
        result[key] = text.strip()
    return result


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def row_digest(rows):
    # Include explicit ordinals and labels; text alone does not identify a dataset.
    return sha256(canonical([[i, text, label] for i, (text, label) in enumerate(rows, 1)]).encode('utf-8'))


def quality_report(rows):
    def groups(key):
        found = defaultdict(list)
        for row_id, (text, label) in enumerate(rows, 1):
            found[key(text)].append((row_id, label))
        duplicates = [items for items in found.values() if len(items) > 1]
        conflicts = [items for items in duplicates if len({label for _, label in items}) > 1]
        def examples(items):
            return [{'row_ids': [row for row, _ in group[:ROW_LIMIT]],
                     'rows': len(group), 'labels': sorted({label for _, label in group}),
                     'row_ids_truncated': len(group) > ROW_LIMIT} for group in items[:GROUP_LIMIT]]
        return {'duplicate_groups': len(duplicates),
                'duplicate_rows': sum(map(len, duplicates)),
                'redundant_rows': sum(len(group) - 1 for group in duplicates),
                'conflicting_groups': len(conflicts),
                'conflicting_rows': sum(map(len, conflicts)),
                'duplicate_examples': examples(duplicates),
                'conflict_examples': examples(conflicts),
                'duplicate_examples_truncated': len(duplicates) > GROUP_LIMIT,
                'conflict_examples_truncated': len(conflicts) > GROUP_LIMIT}
    labels = Counter(label for _, label in rows)
    lengths = sorted(len(text) for text, _ in rows)
    controls = [i for i, (text, _) in enumerate(rows, 1)
                if any(unicodedata.category(char) == 'Cc' and char not in '\t\r\n' for char in text)]
    return {'schema_version': 1, 'total_rows': len(rows),
            'labels': {'0': labels[0], '1': labels[1]},
            'characters': {'minimum': lengths[0], 'maximum': lengths[-1]},
            'exact': groups(lambda text: text), 'normalized': groups(normalize),
            'normalization': NORMALIZATION,
            'control_characters': {'rows': len(controls), 'row_ids': controls[:ROW_LIMIT],
                                   'row_ids_truncated': len(controls) > ROW_LIMIT},
            'limits': {'example_groups': GROUP_LIMIT, 'row_ids_per_group': ROW_LIMIT},
            'note': '仅报告重复与标签冲突，不自动去重、改标签或判定投毒；规范化匹配不证明语义相同，未覆盖语义近重复。'}


def build_document(filename, raw, rows, card=None):
    card = validate_card(card)
    return {'schema_version': 1, 'kind': 'yudun_dataset_import',
            'filename': filename, 'format': 'jsonl' if filename.lower().endswith('.jsonl') else 'csv',
            'raw_sha256': sha256(raw), 'raw_bytes': len(raw), 'rows_sha256': row_digest(rows),
            'card': card, 'missing_card_fields': [key for key, value in card.items() if not value],
            'declaration_note': '数据卡由导入者声明；程序未核实来源、许可或标签真实性。',
            'quality': quality_report(rows)}


def decode_document(text, digest, expected_raw_sha):
    if not isinstance(text, str) or len(text.encode('utf-8')) > MAX_DOCUMENT_BYTES or sha256(text.encode('utf-8')) != digest:
        raise ValueError('数据溯源清单摘要校验失败。')
    try:
        document = json.loads(text)
        valid = (isinstance(document, dict) and document.get('schema_version') == 1
                 and document.get('kind') == 'yudun_dataset_import'
                 and document.get('raw_sha256') == expected_raw_sha
                 and document.get('format') in ('csv', 'jsonl')
                 and isinstance(document.get('filename'), str)
                 and type(document.get('raw_bytes')) is int
                 and 0 < document['raw_bytes'] <= MAX_IMPORT_BYTES
                 and isinstance(document.get('quality'), dict)
                 and validate_card(document.get('card')) == document.get('card'))
    except (ValueError, TypeError) as exc:
        raise ValueError('数据溯源清单协议无效。') from exc
    if not valid:
        raise ValueError('数据溯源清单协议无效。')
    return document
