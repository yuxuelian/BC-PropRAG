"""Offline-only diagnostic: partition answer failures by support availability."""
import argparse
import json
from collections import Counter
from pathlib import Path

from runner_support import ROOT, DATASETS, rows
from score_matched_offline import answer_scores, chunk_id
from path_context import provenance, select_context


def audit(dataset):
    shared = ROOT / 'experiment/shared/00_1000_query'
    run = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    manifest = json.loads((run / 'run-manifest.json').read_text())
    closed = json.loads((run / 'closed.json').read_text())
    queries = rows(shared / f'{dataset}.jsonl')
    gold = rows(shared / f'{dataset}.official_gold_evidence.jsonl')
    labels = {x['id']: x for x in gold}
    if len(labels) != len(gold):
        raise ValueError('duplicate gold ID')
    records = [json.loads(p.read_text()) for p in (run / 'items').glob('*.json')]
    items = {r['id']: r for r in records}
    if (manifest['status'] != 'complete' or closed['status'] != 'closed'
            or closed['completed'] != 1000 or len(records) != len(items) or len(items) != 1000
            or len(queries) != 1000 or set(items) != {q['id'] for q in queries}):
        raise ValueError('invalid frozen result membership')
    openie = ROOT / 'experiment/shared/02_indexs' / dataset / 'openie_results_prop_rag_shared.json'
    sources = provenance(json.loads(openie.read_text())['docs'])
    counts = Counter()
    for q in queries:
        r = items[q['id']]
        if r['question'] != q['question'] or r['status'] != 'success':
            raise ValueError('mismatched record')
        ge = labels[q['id']].get('gold_evidence') or {}
        support = {chunk_id(x['title'], x['text']) for x in ge.get('evidence', [])}
        ok, _ = answer_scores(r['answer'], q['answers'])
        context = set(r['qa_context_keys'])
        ranking = set(r['retrieved_passage_keys'])
        if not context <= ranking:
            raise ValueError('reader context not in ranking')
        bucket = ('unscorable' if not support else 'fully_in_context' if support <= context
                  else 'available_deeper' if support <= ranking else 'missing_from_ranking')
        counts[f'{"correct" if ok else "wrong"}/{bucket}'] += 1
        ranked = r['retrieved_passage_keys']
        k = r['budget_k']
        if r['qa_context_keys'] != ranked[:k] or len(context) != k:
            raise ValueError('historical reader context is not the unique top-k prefix')
        candidate = select_context(ranked, r['retrieval']['paths'], sources, k)
        if len(candidate) != k or len(set(candidate)) != k or not set(candidate) <= ranking:
            raise ValueError('candidate broke frozen ranking/budget contract')
        counts['candidate_changed'] += candidate != r['qa_context_keys']
        if support:
            before, after = support <= context, support <= set(candidate)
            counts['complete_coverage_win'] += after and not before
            counts['complete_coverage_loss'] += before and not after
            counts['support_passage_net'] += len(support & set(candidate)) - len(support & context)
    return dict(counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'experiment/experiment_results'):
        p.error('output must be in experiment results')
    result = {d: audit(d) for d in DATASETS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
