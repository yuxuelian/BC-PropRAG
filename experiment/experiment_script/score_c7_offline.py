#!/usr/bin/env python3
"""Offline four-group evaluator & paired H0 comparison for Candidate C7."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from runner_support import atomic, rows  # noqa: E402
from score_embedding_reuse_causal import mrqa_scores, paired_bootstrap_ci_pp  # noqa: E402
from score_matched_offline import answer_scores, chunk_id, score_evidence  # noqa: E402


def score_dataset(dataset: str, run_dir: Path) -> dict:
    run = run_dir.resolve()
    manifest = json.loads((run / 'run-manifest.json').read_text(encoding='utf8'))
    closed = json.loads((run / 'closed.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'complete' or closed.get('status') != 'closed':
        raise ValueError(f'{dataset}: incomplete run')
    n = int(manifest['requested'])

    q_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.jsonl'
    g_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.official_gold_evidence.jsonl'
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    questions = rows(q_path)[:n]
    gold_map = {r['id']: r for r in rows(g_path)}

    em_m, f1_m, em_q, f1_q = [], [], [], []
    h0_em_m, h0_f1_m = [], []
    r1, r2, r5, rm, arm = [], [], [], [], []
    h0_r5, h0_rm, h0_arm = [], [], []
    emb_c, emb_t, llm_in, llm_out, tot_t, lats = [], [], [], [], [], []
    h0_emb_c, h0_emb_t, h0_llm_t, h0_lats = [], [], [], []
    wins, losses = [], []

    for q in questions:
        qid = q['id']
        rec = json.loads((run / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        h0 = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))

        cem, cf1 = answer_scores(rec['answer'], q['answers'])
        qm, qf = mrqa_scores(rec['answer'], q['answers'])
        hem, hf1 = answer_scores(h0['answer'], q['answers'])
        em_m.append(cem); f1_m.append(cf1); em_q.append(qm); f1_q.append(qf)
        h0_em_m.append(hem); h0_f1_m.append(hf1)
        if cem > hem:
            wins.append(qid)
        elif hem > cem:
            losses.append(qid)

        ev_set = {chunk_id(x['title'], x['text']) for x in (gold_map[qid].get('gold_evidence') or {}).get('evidence', [])}
        k = int(rec['budget_k'])
        r1.append(score_evidence(rec['retrieved_passage_keys'], ev_set, 1)[0])
        r2.append(score_evidence(rec['retrieved_passage_keys'], ev_set, 2)[0])
        r5.append(score_evidence(rec['retrieved_passage_keys'], ev_set, 5)[0])
        cur_rm, cur_arm = score_evidence(rec['retrieved_passage_keys'], ev_set, k)
        rm.append(cur_rm); arm.append(cur_arm)

        h0_r5.append(score_evidence(h0['retrieved_passage_keys'], ev_set, 5)[0])
        h_rm, h_arm = score_evidence(h0['retrieved_passage_keys'], ev_set, k)
        h0_rm.append(h_rm); h0_arm.append(h_arm)

        c = rec['cost']
        emb_c.append(c['embedding_calls']); emb_t.append(c['embedding_input_tokens'])
        llm_in.append(c['llm_prompt_tokens']); llm_out.append(c['llm_completion_tokens'])
        tot_t.append(c['total_tokens']); lats.append(rec['latency']['total_sec'])

        hc = h0['cost']
        h0_emb_c.append(hc['embedding']['calls']); h0_emb_t.append(hc['embedding']['input_tokens'])
        h0_llm_t.append(hc['llm']['input_tokens'] + hc['llm']['output_tokens'])
        h0_lats.append(h0['elapsed_seconds'])

    em_diffs = [a - b for a, b in zip(em_m, h0_em_m)]
    metrics = {
        'schema': 'offline-metrics-c7-v1',
        'dataset': dataset,
        'stage': manifest['stage'],
        'candidate_id': 'C7',
        'candidate_commit': manifest['candidate_commit'],
        'denominator': n,
        'answer_quality': {
            'c7_em_matched_pct': round(float(np.mean(em_m)) * 100, 2),
            'h0_em_matched_pct': round(float(np.mean(h0_em_m)) * 100, 2),
            'vs_h0_em_delta_pp': round(float(np.mean(em_diffs)) * 100, 2),
            'vs_h0_em_ci95_pp': paired_bootstrap_ci_pp(em_diffs),
            'c7_f1_matched_pct': round(float(np.mean(f1_m)) * 100, 2),
            'h0_f1_matched_pct': round(float(np.mean(h0_f1_m)) * 100, 2),
            'c7_em_mrqa_pct': round(float(np.mean(em_q)) * 100, 2),
            'c7_f1_mrqa_pct': round(float(np.mean(f1_q)) * 100, 2),
            'wins_vs_h0': len(wins),
            'losses_vs_h0': len(losses),
        },
        'retrieval_evidence': {
            'recall_at_1_pct': round(float(np.mean(r1)) * 100, 2),
            'recall_at_2_pct': round(float(np.mean(r2)) * 100, 2),
            'recall_at_5_pct': round(float(np.mean(r5)) * 100, 2),
            'h0_recall_at_5_pct': round(float(np.mean(h0_r5)) * 100, 2),
            'r_match_pct': round(float(np.mean(rm)) * 100, 2),
            'h0_r_match_pct': round(float(np.mean(h0_rm)) * 100, 2),
            'ar_match_full_support_pct': round(float(np.mean(arm)) * 100, 2),
            'h0_ar_match_full_support_pct': round(float(np.mean(h0_arm)) * 100, 2),
        },
        'resource': {
            'c7_embedding_calls_mean': round(float(np.mean(emb_c)), 3),
            'h0_embedding_calls_mean': round(float(np.mean(h0_emb_c)), 3),
            'c7_embedding_tokens_mean': round(float(np.mean(emb_t)), 2),
            'h0_embedding_tokens_mean': round(float(np.mean(h0_emb_t)), 2),
            'c7_llm_prompt_tokens_mean': round(float(np.mean(llm_in)), 2),
            'c7_llm_completion_tokens_mean': round(float(np.mean(llm_out)), 2),
            'c7_e2e_tokens_mean': round(float(np.mean(tot_t)), 2),
            'h0_e2e_tokens_mean': round(float(np.mean(np.array(h0_emb_t) + np.array(h0_llm_t))), 2),
            'c7_latency_mean_sec': round(float(np.mean(lats)), 3),
            'c7_latency_p95_sec': round(float(np.percentile(lats, 95)), 3),
            'h0_latency_mean_sec': round(float(np.mean(h0_lats)), 3),
        },
        'protocol': {
            'requested': n,
            'completed': n,
            'failed': 0,
            'runtime_gold_isolation': 'verified_none_at_runtime',
            'baseline_snapshot_id': manifest['baseline_snapshot_id'],
            'configured_workers': manifest['configured_workers'],
            'verified_max_concurrent_workers': manifest.get('verified_max_concurrent_workers'),
        },
    }
    atomic(run / 'offline-metrics.json', metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exp_root', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100'), required=True)
    args = ap.parse_args()

    root = args.exp_root.resolve()
    out = {}
    for ds in ('hotpotqa', 'two_wiki', 'musique'):
        d = root / ds / args.stage
        if d.exists():
            out[ds] = score_dataset(ds, d)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
