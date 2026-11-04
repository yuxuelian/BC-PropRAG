#!/usr/bin/env python3
"""Offline PropRAG metrics; never imports Gold into the inference process.

R@Match and AR@Match follow the manuscript's per-query final BG evidence
budget. A query is unscorable when fewer than K distinct ranked passages were
recorded; a truncated ranking must not be silently treated as a complete one.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BG = ROOT.parents[1] / 'BG-HippoRAG2-code/experiment/sealed/full1000-three-datasets-v1'

def read_rows(path):
    with path.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def norm(text):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text.lower()).split())

def answer_scores(prediction, answers):
    p = norm(prediction)
    em = max((p == norm(a) for a in answers), default=False)
    def f1(answer):
        x, y = p.split(), norm(answer).split()
        common = sum((Counter(x) & Counter(y)).values())
        return 2 * common / (len(x) + len(y)) if common else 0.0
    return float(em), max((f1(a) for a in answers), default=0.0)

def chunk_id(title, text):
    # PropRAG's compute_mdhash_id currently uses the literal passage as its key.
    return 'chunk-' + title + '\n' + text

def score_evidence(ranking, gold, k):
    ranking = list(dict.fromkeys(ranking))
    if not gold or len(ranking) < k:
        return None
    selected = set(ranking[:k])
    return len(selected & gold) / len(gold), float(gold <= selected)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['hotpotqa', 'musique', 'two_wiki'])
    ap.add_argument('--run-dir', required=True, type=Path)
    args = ap.parse_args()
    run = args.run_dir.resolve()
    manifest = json.loads((run / 'run-manifest.json').read_text())
    closed = json.loads((run / 'closed.json').read_text())
    if closed.get('status') != 'closed' or closed.get('requested') != closed.get('completed'):
        raise SystemExit('run is not completely closed')
    data = ROOT / 'experiment/shared/00_1000_query'
    questions = read_rows(data / f'{args.dataset}.jsonl')
    gold_rows = read_rows(data / f'{args.dataset}.official_gold_evidence.jsonl')
    gold = {r['id']: r for r in gold_rows}
    if len(gold) != len(gold_rows):
        raise SystemExit('duplicate gold IDs')
    budget_dir = BG / args.dataset / 'runs/dense-egr/full/items'
    budgets = {}
    for path in budget_dir.glob('*.json'):
        item = json.loads(path.read_text())
        qid = item['id']
        if qid in budgets or item.get('status') != 'success':
            raise SystemExit('invalid or duplicate BG budget item')
        budgets[qid] = len(dict.fromkeys(item['context_ids']))
    expected = int(manifest['limit'])
    selected = questions[:expected]
    if len(selected) != expected or len({x['id'] for x in selected}) != expected:
        raise SystemExit('invalid canonical question prefix')
    found = list((run / 'items').glob('*.json'))
    if len(found) != expected:
        raise SystemExit('item count mismatch')
    per_item = []
    for q in selected:
        qid = q['id']
        row = json.loads((run / 'items' / f'{qid}.json').read_text())
        if row.get('status') != 'success' or row.get('query_id') != qid or row.get('question') != q['question']:
            raise SystemExit(f'item mismatch {qid}')
        g = gold[qid]
        evidence = {chunk_id(x['title'], x['text']) for x in (g.get('gold_evidence') or {}).get('evidence', [])}
        em, f1 = answer_scores(row['answer'], q.get('answers', []))
        k = budgets[qid]
        ev = score_evidence(row['retrieved_passage_keys'], evidence, k)
        per_item.append({'id': qid, 'em': em, 'f1': f1, 'matched_k': k, 'gold_count': len(evidence),
                         'r_match': ev[0] if ev else None, 'ar_match': ev[1] if ev else None,
                         'ranking_count': len(set(row['retrieved_passage_keys'])), 'resource': row['resource']})
    n = len(per_item)
    scored = [x for x in per_item if x['r_match'] is not None]
    usage_keys = ['llm_calls', 'prompt_tokens', 'completion_tokens', 'total_tokens']
    resource = {key: sum(x['resource'][key] for x in per_item) if all(x['resource'].get(key) is not None for x in per_item) else None for key in usage_keys}
    result = {'dataset': args.dataset, 'items': n, 'em': sum(x['em'] for x in per_item) / n,
              'token_f1': sum(x['f1'] for x in per_item) / n,
              'r_match': sum(x['r_match'] for x in scored) / n if len(scored) == n else None,
              'ar_match': sum(x['ar_match'] for x in scored) / n if len(scored) == n else None,
              'matched_scored': len(scored), 'matched_denominator': n,
              'unscored_reasons': 'missing gold or ranking shorter than matched budget' if len(scored) < n else None,
              'resource': resource, 'gold_use': 'offline only', 'bg_budget_source': str(budget_dir)}
    (run / 'matched-per-item.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in per_item), encoding='utf8')
    (run / 'matched-metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
