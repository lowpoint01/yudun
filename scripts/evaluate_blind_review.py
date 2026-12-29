"""Evaluate sealed review decisions against separately supplied simulation truth.

Truth is read only after the queue and decisions have been sealed. Results are
descriptive for this queue; no inference about real-world accuracy or time saved.
"""
import argparse
import json
from pathlib import Path

import apply_blind_review as verifier


def evaluate(source, source_sha, queue, queue_sha, seal, seal_sha, results, results_sha, truth, truth_sha):
    verified = verifier.validate_materials(source, source_sha, queue, queue_sha, seal, seal_sha, results, results_sha)
    actual = json.loads(verifier.pinned(truth, truth_sha, verifier.blind.MAX_MEMBER))
    if (actual.get('schema') != 'yudun.simulation-truth.v1' or actual.get('source_export_sha256') != source_sha
            or not isinstance(actual.get('rows'), dict)):
        raise ValueError('模拟真值必须绑定源导出摘要。')
    mapping = verified['seal']['source_map']
    truth_rows = actual['rows']
    for row_id in mapping.values():
        value = truth_rows.get(str(row_id))
        if type(value) is not bool:
            raise ValueError('所选样本的模拟真值缺失或不是布尔值。')
    events = verified['report']['events']
    counts = {'total': len(verified['items']), 'recorded': len(events), 'unprocessed': len(verified['items']) - len(events),
              'skip': 0, 'restored': 0, 'quarantined': 0, 'injected_restored': 0,
              'not_injected_quarantined': 0, 'injected_decided': 0, 'not_injected_decided': 0,
              'declared_human': 0, 'automated': 0, 'active_ms_recorded': 0}
    reasons = {}
    for event in events:
        payload = event['payload']
        counts[payload['actor']] += 1
        counts['active_ms_recorded'] += payload['active_ms']
        reasons[payload['reason']] = reasons.get(payload['reason'], 0) + 1
        if payload['decision'] == 'skip':
            counts['skip'] += 1
            continue
        injected = truth_rows[str(mapping[event['item_id']])]
        counts['injected_decided' if injected else 'not_injected_decided'] += 1
        counts['restored' if payload['decision'] == 'restore' else 'quarantined'] += 1
        if injected and payload['decision'] == 'restore':
            counts['injected_restored'] += 1
        if not injected and payload['decision'] == 'quarantine':
            counts['not_injected_quarantined'] += 1
    return {'schema': 'yudun.blind-evaluation.v1', 'queue_sha256': queue_sha, 'results_sha256': results_sha,
            'truth_sha256': truth_sha, 'counts': counts, 'reason_counts': reasons,
            'limits': ['只描述本次固定队列；复核者身份及注意力未经验证。',
                       '未注入不等于内容安全或原始标签正确；跳过与未处理不计入已决定分母。',
                       '活动时间为客户端自报，包含自动化记录时不得解释为人工耗时。',
                       '摘要不证明来源真实、盲审成立或独立性。']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'queue', 'seal', 'results', 'truth', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('source-sha', 'queue-sha', 'seal-sha', 'results-sha', 'truth-sha'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = evaluate(args.source, args.source_sha, args.queue, args.queue_sha, args.seal, args.seal_sha,
                      args.results, args.results_sha, args.truth, args.truth_sha)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({'output': str(args.output), 'recorded': result['counts']['recorded']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
