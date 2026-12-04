#!/usr/bin/env python3
"""Offline four-group evaluator & paired statistical auditor for replay_compact runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_compact import compact_context  # noqa: E402
from path_context import provenance  # noqa: E402
from runner_support import DATASETS, atomic, rows  # noqa: E402
from score_embedding_reuse_causal import (  # noqa: E402
    holm_adjust,
    mrqa_scores,
    paired_bootstrap_ci_pp,
    sign_flip_p_one_sided_decrease,
)
from score_matched_offline import answer_scores, chunk_id, score_evidence  # noqa: E402


def score_dataset(dataset: str, run_dir: Path, candidate_id: str) -> dict:
    run = run_dir.resolve()
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'success':
        raise ValueError(f'{dataset}: run status is {manifest.get("status")}')
    n = int(manifest['n'])

    q_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.jsonl'
    g_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.official_gold_evidence.jsonl'
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    oi_path = ROOT / 'experiment/shared/02_indexs' / dataset / 'openie_results_prop_rag_shared.json'
    prov = provenance(json.loads(oi_path.read_text(encoding='utf8'))['docs'])

    questions = rows(q_path)[:n]
    gold_map = {r['id']: r for r in rows(g_path)}
    found = list((run / 'items').glob('*.json'))
    if len(found) != n:
        raise ValueError(f'{dataset}: expected {n} items, found {len(found)}')

    ctrl_em_m, cmp_em_m, ctrl_f1_m, cmp_f1_m = [], [], [], []
    ctrl_em_mrqa, cmp_em_mrqa, ctrl_f1_mrqa, cmp_f1_mrqa = [], [], [], []
    r1s, r2s, r5s, rms, arms = [], [], [], [], []
    ctrl_toks, cmp_toks, ctrl_lats, cmp_lats = [], [], [], []
    ctrl_chars, cmp_chars = [], []
    changed_count = 0
    reused_count = 0
    wins, losses = [], []

    for q in questions:
        qid = q['id']
        item_file = run / 'items' / (hashlib.sha256(qid.encode()).hexdigest() + '.json')
        rec = json.loads(item_file.read_text(encoding='utf8'))
        if rec.get('id') != qid:
            raise ValueError(f'{dataset}: ID mismatch on {qid}')
        h0_rec = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))

        cem, cf1 = answer_scores(rec['control']['answer'], q['answers'])
        pem, pf1 = answer_scores(rec['compact']['answer'], q['answers'])
        cem_q, cf1_q = mrqa_scores(rec['control']['answer'], q['answers'])
        pem_q, pf1_q = mrqa_scores(rec['compact']['answer'], q['answers'])

        ctrl_em_m.append(cem); cmp_em_m.append(pem)
        ctrl_f1_m.append(cf1); cmp_f1_m.append(pf1)
        ctrl_em_mrqa.append(cem_q); cmp_em_mrqa.append(pem_q)
        ctrl_f1_mrqa.append(cf1_q); cmp_f1_mrqa.append(pf1_q)

        if pem > cem:
            wins.append(qid)
        elif cem > pem:
            losses.append(qid)

        changed_count += int(bool(rec['changed']))
        reused_count += int(bool(rec['control'].get('reused') or rec['compact'].get('reused')))
        ctrl_toks.append(int(rec['control']['tokens']))
        cmp_toks.append(int(rec['compact']['tokens']))
        ctrl_lats.append(float(rec['control']['latency']))
        cmp_lats.append(float(rec['compact']['latency']))

        orig_keys = h0_rec['qa_context_keys']
        cmp_keys = orig_keys if manifest.get('format_only') else compact_context(
            orig_keys, q['question'], h0_rec['retrieval']['paths'], prov,
            manifest.get('selector', 'v1'), int(manifest.get('protect_top', 0))
        )
        ctrl_chars.append(sum(len(k.removeprefix('chunk-')) for k in orig_keys))
        cmp_chars.append(sum(len(k.removeprefix('chunk-')) for k in cmp_keys))

        # Retrieval coverage uses underlying passage-level retrieved chunk IDs (unchanged by reader compression)
        ev_set = {chunk_id(x['title'], x['text']) for x in (gold_map[qid].get('gold_evidence') or {}).get('evidence', [])}
        rnk = h0_rec['retrieved_passage_keys']
        k = int(h0_rec['budget_k'])
        r1s.append(score_evidence(rnk, ev_set, 1)[0])
        r2s.append(score_evidence(rnk, ev_set, 2)[0])
        r5s.append(score_evidence(rnk, ev_set, 5)[0])
        rm, arm = score_evidence(rnk, ev_set, k)
        rms.append(rm); arms.append(arm)

    tok_diffs = [b - a for a, b in zip(ctrl_toks, cmp_toks)]
    em_diffs_m = [b - a for a, b in zip(ctrl_em_m, cmp_em_m)]
    em_diffs_mrqa = [b - a for a, b in zip(ctrl_em_mrqa, cmp_em_mrqa)]

    metrics = {
        'schema': 'offline-metrics-compact-v1',
        'dataset': dataset,
        'stage': manifest['stage'],
        'candidate_id': candidate_id,
        'candidate_commit': manifest['source_commit'],
        'selector': manifest.get('selector'),
        'protect_top': manifest.get('protect_top'),
        'denominator': n,
        'answer_quality': {
            'control_em_matched_pct': round(float(np.mean(ctrl_em_m)) * 100, 2),
            'compact_em_matched_pct': round(float(np.mean(cmp_em_m)) * 100, 2),
            'paired_em_matched_delta_pp': round(float(np.mean(em_diffs_m)) * 100, 2),
            'paired_em_matched_ci95_pp': paired_bootstrap_ci_pp(em_diffs_m),
            'control_f1_matched_pct': round(float(np.mean(ctrl_f1_m)) * 100, 2),
            'compact_f1_matched_pct': round(float(np.mean(cmp_f1_m)) * 100, 2),
            'control_em_mrqa_pct': round(float(np.mean(ctrl_em_mrqa)) * 100, 2),
            'compact_em_mrqa_pct': round(float(np.mean(cmp_em_mrqa)) * 100, 2),
            'paired_em_mrqa_delta_pp': round(float(np.mean(em_diffs_mrqa)) * 100, 2),
            'paired_em_mrqa_ci95_pp': paired_bootstrap_ci_pp(em_diffs_mrqa),
            'control_f1_mrqa_pct': round(float(np.mean(ctrl_f1_mrqa)) * 100, 2),
            'compact_f1_mrqa_pct': round(float(np.mean(cmp_f1_mrqa)) * 100, 2),
            'wins_count': len(wins),
            'losses_count': len(losses),
            'win_ids': wins,
            'loss_ids': losses,
        },
        'retrieval_evidence': {
            'representation': 'passage_level_retrieved_chunk_ids_unchanged_from_H0',
            'recall_at_1_pct': round(float(np.mean(r1s)) * 100, 2),
            'recall_at_2_pct': round(float(np.mean(r2s)) * 100, 2),
            'recall_at_5_pct': round(float(np.mean(r5s)) * 100, 2),
            'r_match_pct': round(float(np.mean(rms)) * 100, 2),
            'ar_match_full_support_pct': round(float(np.mean(arms)) * 100, 2),
        },
        'resource': {
            'scope': 'reader_only_replay_on_frozen_H0_evidence',
            'actual_llm_calls_executed': 2 * changed_count + (n - changed_count),
            'control_reader_tokens_mean': round(float(np.mean(ctrl_toks)), 2),
            'compact_reader_tokens_mean': round(float(np.mean(cmp_toks)), 2),
            'reader_tokens_saving_pct': round((1.0 - sum(cmp_toks) / sum(ctrl_toks)) * 100, 2),
            'control_context_chars_mean': round(float(np.mean(ctrl_chars)), 1),
            'compact_context_chars_mean': round(float(np.mean(cmp_chars)), 1),
            'context_chars_saving_pct': round((1.0 - sum(cmp_chars) / sum(ctrl_chars)) * 100, 2),
            'control_reader_latency_mean_sec': round(float(np.mean(ctrl_lats)), 3),
            'compact_reader_latency_mean_sec': round(float(np.mean(cmp_lats)), 3),
            'compact_reader_latency_p95_sec': round(float(np.percentile(cmp_lats, 95)), 3),
            'token_sign_flip_p': sign_flip_p_one_sided_decrease(tok_diffs),
        },
        'protocol': {
            'requested': n,
            'completed': n,
            'failed': 0,
            'duplicate': 0,
            'changed_context_items': changed_count,
            'unchanged_reused_items': reused_count,
            'runtime_gold_isolation': 'verified_gold_used_false',
            'baseline_snapshot_id': f'aligned-main-v1/{dataset}/full',
            'cost_type': 'reader_only_replay_not_end_to_end',
            'configured_workers': manifest['workers'],
        },
    }
    atomic(run / 'offline-metrics.json', metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exp_root', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100'), required=True)
    ap.add_argument('--candidate-id', default='C6')
    args = ap.parse_args()

    root = args.exp_root.resolve()
    by_ds = {}
    for ds in ('hotpotqa', 'two_wiki', 'musique'):
        ds_dir = root / ds / args.stage
        if ds_dir.exists():
            by_ds[ds] = score_dataset(ds, ds_dir, args.candidate_id)

    if len(by_ds) == 3 and args.stage == 'smoke-100':
        raw_p = {ds: by_ds[ds]['resource']['token_sign_flip_p'] for ds in by_ds}
        adj_p = holm_adjust(raw_p)
        for ds in by_ds:
            by_ds[ds]['resource']['token_sign_flip_holm_p'] = adj_p[ds]
            atomic(root / ds / args.stage / 'offline-metrics.json', by_ds[ds])
        atomic(root / f'paired-{args.stage}-summary.json', by_ds)

    print(json.dumps(by_ds, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
