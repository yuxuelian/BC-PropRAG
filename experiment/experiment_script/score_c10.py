#!/usr/bin/env python3
"""Offline evaluator for C10 HotpotQA ablation against C7a (control) and H0 (reference)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from runner_support import atomic, rows, sha  # noqa: E402
from score_embedding_reuse_causal import mrqa_scores, paired_bootstrap_ci_pp  # noqa: E402
from score_matched_offline import answer_scores, chunk_id  # noqa: E402


def exact_one_sided_binom_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=Path)
    args = ap.parse_args()

    run = args.run_dir.resolve()
    out_file = run / 'offline-metrics.json'
    if out_file.exists():
        raise SystemExit(f'Refusing to overwrite existing {out_file}')

    manifest = json.loads((run / 'run-manifest.json').read_text(encoding='utf8'))
    closed = json.loads((run / 'closed.json').read_text(encoding='utf8'))
    n = int(manifest['requested'])
    if manifest['status'] != 'complete' or closed['completed'] != n:
        raise SystemExit('Run not complete/closed')

    c7a_root = Path(manifest['source'])
    ds = manifest['dataset']
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / ds / 'full'
    qs = rows(ROOT / 'experiment/shared/00_1000_query' / f'{ds}.jsonl')[:n]
    golds = {r['id']: r for r in rows(ROOT / 'experiment/shared/00_1000_query' / f'{ds}.official_gold_evidence.jsonl')}

    h0_em, c7_em, c10_em = [], [], []
    h0_f1, c7_f1, c10_f1 = [], [], []
    h0_ar, c7_ar, c10_ar = [], [], []
    h0_tok, c7_tok, c10_tok = 0, 0, 0
    proposed, changed = 0, 0
    wins, losses, ar_wins, ar_losses = [], [], [], []

    for q in qs:
        qid = q['id']
        r10 = json.loads((run / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        r7 = json.loads((c7a_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        rh = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        if r10['runtime_gold_access'] != 'none' or r10['source_sha256'] != sha(c7a_root / 'items' / f'{qid}.json'):
            raise SystemExit(f'Audit failed on {qid}')

        ev = {chunk_id(x['title'], x['text']) for x in (golds[qid].get('gold_evidence') or {}).get('evidence', [])}
        eh, fh = answer_scores(rh['answer'], q['answers'])
        e7, f7 = answer_scores(r7['answer'], q['answers'])
        e10, f10 = answer_scores(r10['answer'], q['answers'])
        h0_em.append(eh); c7_em.append(e7); c10_em.append(e10)
        h0_f1.append(fh); c7_f1.append(f7); c10_f1.append(f10)

        ah = float(ev <= set(rh['qa_context_keys']))
        a7 = float(ev <= set(r7['qa_context_keys']))
        a10 = float(ev <= set(r10['context']))
        h0_ar.append(ah); c7_ar.append(a7); c10_ar.append(a10)

        if e10 > e7:
            wins.append(qid)
        elif e7 > e10:
            losses.append(qid)
        if a10 > a7:
            ar_wins.append(qid)
        elif a7 > a10:
            ar_losses.append(qid)

        h0_tok += rh['cost']['embedding']['input_tokens'] + rh['cost']['llm']['input_tokens'] + rh['cost']['llm']['output_tokens']
        c7_tok += r7['cost']['embedding']['input_tokens'] + r7['cost']['llm']['input_tokens'] + r7['cost']['llm']['output_tokens']
        c10_tok += r10['embedding_tokens'] + r10['prompt_tokens'] + r10['completion_tokens']
        proposed += int(r10['proposed'])
        changed += int(r10['changed'])

    em_diffs = [a - b for a, b in zip(c10_em, c7_em)]
    em_vs_h0_diffs = [a - b for a, b in zip(c10_em, h0_em)]
    ar_diffs = [a - b for a, b in zip(c10_ar, c7_ar)]
    res = {
        'candidate': 'C10',
        'dataset': ds,
        'stage': manifest['stage'],
        'denominator': n,
        'proposed_swaps': proposed,
        'accepted_swaps': changed,
        'arms': {
            'H0': {'em_pct': round(float(np.mean(h0_em)) * 100, 2), 'f1_pct': round(float(np.mean(h0_f1)) * 100, 2), 'full_evidence_pct': round(float(np.mean(h0_ar)) * 100, 2), 'total_tokens': h0_tok},
            'C7a': {'em_pct': round(float(np.mean(c7_em)) * 100, 2), 'f1_pct': round(float(np.mean(c7_f1)) * 100, 2), 'full_evidence_pct': round(float(np.mean(c7_ar)) * 100, 2), 'total_tokens': c7_tok, 'saving_vs_h0_pct': round((1 - c7_tok / h0_tok) * 100, 2)},
            'C10': {'em_pct': round(float(np.mean(c10_em)) * 100, 2), 'f1_pct': round(float(np.mean(c10_f1)) * 100, 2), 'full_evidence_pct': round(float(np.mean(c10_ar)) * 100, 2), 'total_tokens': c10_tok, 'saving_vs_h0_pct': round((1 - c10_tok / h0_tok) * 100, 2)},
        },
        'paired_c10_vs_c7a': {
            'em_delta_pp': round(float(np.mean(em_diffs)) * 100, 2),
            'em_ci95_pp': paired_bootstrap_ci_pp(em_diffs),
            'em_wins': len(wins),
            'em_losses': len(losses),
            'em_one_sided_binom_p': round(exact_one_sided_binom_p(len(wins), len(losses)), 6),
            'ar_delta_pp': round(float(np.mean(ar_diffs)) * 100, 2),
            'ar_wins': len(ar_wins),
            'ar_losses': len(ar_losses),
            'ar_one_sided_binom_p': round(exact_one_sided_binom_p(len(ar_wins), len(ar_losses)), 6),
            'win_ids': wins[:20],
            'loss_ids': losses[:20],
        },
        'paired_c10_vs_h0': {
            'em_delta_pp': round(float(np.mean(em_vs_h0_diffs)) * 100, 2),
            'em_ci95_pp': paired_bootstrap_ci_pp(em_vs_h0_diffs),
        },
        'protocol': {
            'runtime_gold_isolation': 'verified_none_at_runtime',
            'gold_used_offline_only': True,
            'generation_calls': changed,
        },
    }
    atomic(out_file, res)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
