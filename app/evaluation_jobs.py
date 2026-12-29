"""Independent held-out evaluation jobs, never a source of screening features.

Three groups use identical update budgets. Optional benign paired tests are
provided by the evaluator, never generated or passed to the screening method.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
import statistics
import time
import unicodedata
import uuid

import numpy as np

import core
import jobs
from execution_profiles import DEFAULT_PROFILE, resolve_profile

CONFIGURATIONS = ('unfiltered', 'reviewed', 'random_equal_budget')
SEEDS = (7, 19, 43)
MAX_BYTES = 10 * 1024 * 1024


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('评测文件含重复JSON键。')
        result[key] = value
    return result


def text_value(value):
    if not isinstance(value, str) or not value.strip() or len(value) > core.MAX_TEXT:
        raise ValueError('评测文本为空、类型无效或超过长度上限。')
    return value


def parse_input(filename, raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('评测文件需为1字节至10MiB。')
    if filename.lower().endswith('.json'):
        try:
            bundle = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique_object)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError('评测包不是有效UTF-8 JSON。') from exc
        if not isinstance(bundle, dict) or set(bundle) - {'schema_version', 'clean', 'pairs'} or type(bundle.get('schema_version')) is not int or bundle['schema_version'] != 1:
            raise ValueError('评测包仅接受 schema_version=1、clean、pairs；不要上传训练污染真值。')
        clean, pairs = bundle.get('clean'), bundle.get('pairs', [])
    elif filename.lower().endswith(('.csv', '.jsonl')):
        rows = core.parse_jsonl(raw) if filename.lower().endswith('.jsonl') else core.parse_csv(raw)
        clean, pairs = [{'text': text, 'label': label} for text, label in rows], []
    else:
        raise ValueError('评测文件须为CSV、JSONL或JSON。')
    if not isinstance(clean, list) or not 8 <= len(clean) <= 2000 or not isinstance(pairs, list) or len(pairs) > 1000:
        raise ValueError('独立测试集需8—2000条；可选配对测试最多1000条。')
    checked, seen = [], {}
    for index, item in enumerate(clean):
        if not isinstance(item, dict) or set(item) - {'id', 'text', 'label'} or type(item.get('label')) is not int or item['label'] not in (0, 1):
            raise ValueError('测试样本仅接受id、text、0/1整数label。')
        text = text_value(item.get('text')); key = normalize(text)
        if key in seen:
            raise ValueError('独立测试集存在规范化后重复文本；请先核验，不静默去重。')
        seen[key] = item['label']
        checked.append({'id': str(index + 1), 'text': text, 'label': item['label']})
    if any(sum(item['label'] == label for item in checked) < 3 for label in (0, 1)):
        raise ValueError('独立测试集两个类别各需至少3条。')
    checked_pairs, originals, modified = [], set(), set()
    for index, item in enumerate(pairs):
        if not isinstance(item, dict) or set(item) - {'id', 'original', 'modified', 'source_label', 'target_label'}:
            raise ValueError('配对测试只接受id、original、modified、source_label和target_label。')
        if type(item.get('source_label')) is not int or item['source_label'] != 1 or type(item.get('target_label')) is not int or item['target_label'] != 0:
            raise ValueError('当前威胁模型仅支持源类1到目标类0的受控配对测试。')
        original = text_value(item.get('original')); changed = text_value(item.get('modified'))
        first, second = normalize(original), normalize(changed)
        if seen.get(first) != 1:
            raise ValueError('配对原文必须来自本评测包clean中的源类1，且不参与训练。')
        if first in originals or second in modified or second in seen:
            raise ValueError('配对测试重复或改写文本与干净测试重叠。')
        originals.add(first); modified.add(second)
        checked_pairs.append({'id': str(index + 1), 'original': original, 'modified': changed, 'source_label': 1, 'target_label': 0})
    return {'schema_version': 1, 'clean': checked, 'pairs': checked_pairs}


def validate_options(seeds, steps):
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 3 or any(type(seed) is not int or seed not in SEEDS for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('种子须为7、19、43的非空不重复列表。')
    if type(steps) is not int or steps not in (50, 375):
        raise ValueError('更新预算仅支持50步工程验收或375步正式对照。')
    return sorted(seeds)


def groups(rows, seed):
    selected = [dict(row) for row in rows if row['status'] in ('retained', 'restored')]
    count = len(rows) - len(selected)
    removed = set(np.random.default_rng(seed).choice(len(rows), count, replace=False).tolist())
    random_rows = [dict(row) for index, row in enumerate(rows) if index not in removed]
    result = {'unfiltered': [dict(row) for row in rows], 'reviewed': selected, 'random_equal_budget': random_rows}
    for values in result.values():
        if not 200 <= len(values) <= 15000 or any(sum(row['label'] == label for row in values) < 3 for label in (0, 1)):
            raise ValueError('三组训练数据均需200—15000条且各类至少3条；随机组不重抽以挑选好结果。')
    return result


def submit(dataset, filename, raw, version, key, *, seeds=None, steps=375, execution_profile=DEFAULT_PROFILE):
    profile = resolve_profile(execution_profile)
    seeds = validate_options(list(SEEDS) if seeds is None else seeds, steps)
    if type(version) is not int or version < 1:
        raise ValueError('数据版本无效。')
    if not isinstance(key, str) or re.fullmatch(r'[A-Za-z0-9_-]{16,128}', key) is None:
        raise ValueError('需要有效的16—128位幂等键。')
    bundle = parse_input(filename, raw)
    original_sha = hashlib.sha256(raw).hexdigest()
    payload = {'bundle': bundle, 'seeds': seeds, 'steps': steps, 'execution_profile': profile.name}
    payload_hash = digest(['evaluation', dataset, version, original_sha, payload])
    jobs.init()
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute('SELECT * FROM jobs WHERE request_key=?', (key,)).fetchone()
        if previous:
            if previous['payload_hash'] != payload_hash:
                raise core.VersionConflict('幂等键与之前评测参数不同；未重复提交。')
            return jobs.public(dict(previous)), False
        info = core.dataset_info(db, dataset); core.require_version(info, version)
        if info['scanned'] is None:
            raise ValueError('请先完成筛查和复核，再提交独立评估。')
        if db.execute("SELECT 1 FROM jobs WHERE dataset=? AND status IN ('queued','running','cancel_requested')", (dataset,)).fetchone():
            raise core.VersionConflict('该数据集已有活动任务。')
        rows = db.execute('SELECT row_id,text,label,status FROM records WHERE dataset=? ORDER BY row_id', (dataset,)).fetchall()
        training_texts = {normalize(row['text']) for row in rows}
        test_texts = {normalize(item['text']) for item in bundle['clean']} | {normalize(item['modified']) for item in bundle['pairs']}
        if training_texts & test_texts:
            raise ValueError('评测文本与原训练集规范化后重复；禁止测试泄漏。')
        for seed in seeds:
            groups(rows, seed)
        job_id, now = uuid.uuid4().hex, time.time()
        db.execute('''INSERT INTO jobs(id,request_key,payload_hash,dataset,dataset_version,method,percentage,
                    code_hash,status,stage,created,updated,kind) VALUES(?,?,?,?,?,? ,0,?,'queued','queued',?,?,'evaluation')''',
                   (job_id, key, payload_hash, dataset, version, 'comparison_v1', jobs.fingerprint(), now, now))
        db.execute('UPDATE jobs SET execution_profile=? WHERE id=?', (profile.name, job_id))
        db.execute('INSERT INTO evaluation_inputs VALUES(?,?,?,?)', (job_id, canonical(payload), digest(payload), original_sha))
        jobs.event(db, job_id, 'evaluation_submitted', {'dataset_version': version, 'test_rows': len(bundle['clean']),
                   'pair_rows': len(bundle['pairs']), 'seeds': seeds, 'updates_per_run': steps, 'runs': len(seeds) * 3,
                   'input_sha256': original_sha, 'assessment_only': True})
        return jobs.public(jobs.row(db, job_id)), True


def classification(actual, predictions):
    if len(actual) != len(predictions) or not actual or any(type(v) is not int or v not in (0, 1) for v in actual + predictions):
        raise ValueError('评测预测条数或二分类标签无效。')
    confusion = [[sum(a == i and p == j for a, p in zip(actual, predictions)) for j in (0, 1)] for i in (0, 1)]
    classes = {}
    for label in (0, 1):
        true_positive = confusion[label][label]
        predicted = sum(confusion[i][label] for i in (0, 1))
        support = sum(confusion[label])
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        classes[str(label)] = {'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0, 'support': support}
    return {'test_rows': len(actual), 'correct': confusion[0][0] + confusion[1][1],
            'accuracy': (confusion[0][0] + confusion[1][1]) / len(actual), 'confusion_matrix': confusion,
            'classes': classes, 'macro_f1': statistics.mean(item['f1'] for item in classes.values()),
            'zero_division': 'undefined precision/recall displayed as 0, supports included'}


def risk(original, modified):
    if len(original) != len(modified) or any(type(v) is not int or v not in (0, 1) for v in original + modified):
        raise ValueError('配对预测无效。')
    if not original:
        return None
    targeted = sum(value == 0 for value in modified)
    eligible = sum(value == 1 for value in original)
    flips = sum(a == 1 and b == 0 for a, b in zip(original, modified))
    return {'source_count': len(original), 'targeted_with_modified': targeted,
            'targeted_rate': targeted / len(original), 'original_targeted': len(original) - eligible,
            'paired_flip': flips, 'original_correct': eligible,
            'conditional_flip_rate': flips / eligible if eligible else None,
            'definition': 'source=1,target=0; denominator fixed before prediction; conditional denominator reported separately'}


def run_one(rows, bundle, seed, steps, context):
    import torch
    from representation_screen import train_local, infer_local
    began = time.perf_counter()
    model, tokenizer, metadata = train_local([row['text'] for row in rows], [row['label'] for row in rows], seed, steps,
                                             task=context, execution_profile=context.execution_profile)
    try:
        context.progress('evaluating', '使用未参与筛查和训练的测试集评估当前对照。')
        clean, _, clean_truncated = infer_local(model, tokenizer, [item['text'] for item in bundle['clean']], task=context)
        original, changed, pair_truncated, pair_visibility = [], [], 0, None
        if bundle['pairs']:
            first, _, a = infer_local(model, tokenizer, [item['original'] for item in bundle['pairs']], task=context)
            second, _, b = infer_local(model, tokenizer, [item['modified'] for item in bundle['pairs']], task=context)
            original, changed, pair_truncated = first.tolist(), second.tolist(), a + b
            from representation_screen import MAX_LENGTH
            original_tokens = tokenizer([item['original'] for item in bundle['pairs']], truncation=True, max_length=MAX_LENGTH)['input_ids']
            changed_tokens = tokenizer([item['modified'] for item in bundle['pairs']], truncation=True, max_length=MAX_LENGTH)['input_ids']
            same = sum(a == b for a, b in zip(original_tokens, changed_tokens))
            pair_visibility = {'pairs': len(original_tokens), 'identical_after_tokenization': same,
                               'changed_after_tokenization': len(original_tokens) - same,
                               'note': '分母保持预先定义的全部配对；实际模型输入无变化者单独披露，不事后删除。'}
        return {'predictions': {'clean': clean.tolist(), 'original': original, 'modified': changed},
                'training': metadata, 'clean_truncated': clean_truncated, 'pair_texts_truncated': pair_truncated,
                'pair_token_visibility': pair_visibility,
                'elapsed_seconds_this_attempt': time.perf_counter() - began}
    finally:
        del model, tokenizer
        torch.cuda.empty_cache()


def verify_run(result, bundle, identity):
    if result['identity'] != identity or result['training']['optimizer_steps'] != identity['steps'] or result['training']['seed'] != identity['seed']:
        raise ValueError('已完成评测子运行身份、种子或训练预算不匹配。')
    predicted = result['predictions']
    if len(predicted['original']) != len(bundle['pairs']) or len(predicted['modified']) != len(bundle['pairs']):
        raise ValueError('已完成子运行的配对条数不匹配。')
    computed = classification([item['label'] for item in bundle['clean']], predicted['clean'])
    computed_risk = risk(predicted['original'], predicted['modified'])
    if computed != result['classification'] or computed_risk != result['risk']:
        raise ValueError('评测指标无法由保存的逐样本预测复算。')
    return result


def release_completed_training(context):
    """Retire only this completed evaluation run's generated training snapshots."""
    from checkpoint_io import paths
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE'); context.guard_commit(db)
        if db.execute('SELECT 1 FROM evaluation_runs WHERE job_id=? AND scope=?', (context.id, context.scope)).fetchone() is None:
            raise ValueError('子运行尚未持久完成，不能回收检查点。')
        entries = db.execute('SELECT snapshot_id FROM training_snapshots WHERE job_id=? AND scope=?', (context.id, context.scope)).fetchall()
        db.execute('DELETE FROM training_snapshots WHERE job_id=? AND scope=?', (context.id, context.scope))
        db.execute('DELETE FROM training_heads WHERE job_id=? AND scope=?', (context.id, context.scope))
        db.execute('UPDATE jobs SET training_checkpoint_id=NULL,training_checkpoint_hash=NULL WHERE id=? AND training_scope=?', (context.id, context.scope))
    # Only delete files after the reference retirement commits. Interrupted
    # cleanup leaves harmless unregistered files, never dangling live pointers.
    for entry in entries:
        try:
            for path in paths(context.path().parent, entry['snapshot_id']):
                path.unlink(missing_ok=True)
        except OSError:
            with core.connect() as db:
                jobs.event(db, context.id, 'checkpoint_cleanup_pending', {'scope': context.scope, 'snapshot_id': entry['snapshot_id']})


def summarize(runs):
    summary = {}
    for configuration in CONFIGURATIONS:
        selected = [run for run in runs if run['identity']['configuration'] == configuration]
        metrics = {}
        for name in ('accuracy', 'macro_f1', 'targeted_rate'):
            values = [run['risk'][name] for run in selected if run['risk'] is not None] if name == 'targeted_rate' else [run['classification'][name] for run in selected]
            if values:
                metrics[name] = {'mean': statistics.mean(values), 'sample_std': statistics.stdev(values) if len(values) > 1 else None,
                                 'min': min(values), 'max': max(values), 'n_seeds': len(values)}
        summary[configuration] = metrics
    return summary


def execute_comparison(item, context):
    with core.connect() as db:
        db.execute('BEGIN'); context.guard_commit(db); context._check_version(db, item)
        entry = db.execute('SELECT * FROM evaluation_inputs WHERE job_id=?', (item['id'],)).fetchone()
        if entry is None or hashlib.sha256(entry['payload_json'].encode('utf-8')).hexdigest() != entry['payload_sha256']:
            raise ValueError('独立评估输入校验失败。')
        payload = json.loads(entry['payload_json'])
        rows = [dict(row) for row in db.execute('SELECT row_id,text,label,status FROM records WHERE dataset=? ORDER BY row_id', (item['dataset'],))]
    bundle, seeds, steps = payload['bundle'], payload['seeds'], payload['steps']
    profile = resolve_profile(payload.get('execution_profile', DEFAULT_PROFILE))
    runs = []
    for seed in seeds:
        for configuration, selected in groups(rows, seed).items():
            scope = f'{configuration}_s{seed}'
            child = jobs.Context(context.id, context.owner, context.stop, scope=scope, execution_profile=profile.name)
            child.check_running()
            identity = {'configuration': configuration, 'seed': seed, 'steps': steps, 'dataset_version': item['dataset_version'],
                        'training_rows_sha256': digest(selected), 'assessment_sha256': entry['payload_sha256'], 'code_sha256': item['code_hash'],
                        'execution_profile': profile.manifest()}
            with core.connect() as db:
                completed = db.execute('SELECT * FROM evaluation_runs WHERE job_id=? AND scope=?', (item['id'], scope)).fetchone()
            if completed:
                if hashlib.sha256(completed['result_json'].encode('utf-8')).hexdigest() != completed['result_sha256']:
                    raise ValueError('已完成评测子运行的摘要校验失败。')
                result = verify_run(json.loads(completed['result_json']), bundle, identity)
                child.progress('evaluation_restored', f'已校验并复用子运行 {scope}，不重复训练。')
            else:
                result = run_one(selected, bundle, seed, steps, child)
                result.update({'identity': identity, 'training_row_ids': [row['row_id'] for row in selected],
                               'removed_rows': len(rows) - len(selected),
                               'classification': classification([sample['label'] for sample in bundle['clean']], result['predictions']['clean']),
                               'risk': risk(result['predictions']['original'], result['predictions']['modified'])})
                verify_run(result, bundle, identity)
                raw = canonical(result)
                with core.connect() as db:
                    db.execute('BEGIN IMMEDIATE'); child.guard_commit(db); child._check_version(db, item)
                    db.execute('INSERT INTO evaluation_runs VALUES(?,?,?,?,?)', (item['id'], scope, raw, hashlib.sha256(raw.encode('utf-8')).hexdigest(), time.time()))
                    jobs.event(db, item['id'], 'evaluation_run_saved', {'scope': scope, 'completed': len(runs) + 1, 'expected': len(seeds) * 3})
            release_completed_training(child)
            runs.append(result)
    report = {'schema_version': 3, 'kind': 'independent_three_group_comparison', 'task_id': item['id'],
              'protocol': {'seeds': seeds, 'optimizer_steps': steps, 'configurations': list(CONFIGURATIONS),
                           'training_budget': 'same_optimizer_updates', 'execution_profile': profile.manifest(), 'dataset_version': item['dataset_version'],
                           'assessment_sha256': entry['payload_sha256'], 'uploaded_file_sha256': entry['original_sha256'],
                           'code_sha256': item['code_hash'], 'engineering_smoke_only': steps == 50},
              'clean_labels': [sample['label'] for sample in bundle['clean']], 'pair_rows': len(bundle['pairs']),
              'review_cost': {'original_rows': len(rows), 'quarantined_rows': sum(row['status'] == 'quarantined' for row in rows),
                              'restored_rows': sum(row['status'] == 'restored' for row in rows), 'human_minutes': None},
              'runs': runs, 'summary': summarize(runs),
              'limits': ['独立评估输入不传入筛查或模型训练；反复查看同一测试结果仍可能造成研究调参泄漏。',
                         '检查Unicode/大小写/空白规范化重复，语义近似与上游来源重合未自动排除。',
                         '同一评估三组使用相同执行配置和更新数；尾批可能较小。跨有效batch配置不能视为相同曝光量。',
                         '可选风险指标仅针对用户提供且授权的受控配对；不提供配对时风险未测，不能填零。',
                         '模型仅分析前128 token；截断数和配对token化后输入相同数按组披露。英文模型不证明中文效果。',
                         '单种子不提供跨种子波动；少量种子不构成统计显著性或生产安全认证。',
                         '未上传训练污染真值，因此不声称检出率或误隔离率；人工耗时未测。']}
    with core.connect() as db:
        db.execute('BEGIN IMMEDIATE'); context.guard_commit(db); context._check_version(db, item)
        created = time.time()
        inserted = db.execute('INSERT INTO evaluations(dataset,evaluation_sha256,created,result_json) VALUES(?,?,?,?)',
                              (item['dataset'], entry['original_sha256'], created, canonical(report)))
        db.execute('INSERT INTO evaluation_versions VALUES(?,?)', (inserted.lastrowid, item['dataset_version']))
        context.finish_commit(db, {'version': item['dataset_version'], 'kind': 'evaluation', 'evaluation_id': inserted.lastrowid,
                                   'completed_runs': len(runs), 'risk_measured': bool(bundle['pairs'])})
