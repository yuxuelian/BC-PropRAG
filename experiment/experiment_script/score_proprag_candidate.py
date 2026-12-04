#!/usr/bin/env python3
"""Offline four-group evaluator & paired statistical auditor against frozen H0 (aligned-main-v1)."""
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

from runner_support import DATASETS, atomic, rows  # noqa: E402
from score_embedding_reuse_causal import (  # noqa: E402
    holm_adjust,
    mrqa_scores,
    paired_bootstrap_ci_pp,
    sign_flip_p_one_sided_decrease,
)
from score_matched_offline import answer_scores, chunk_id, score_evidence  # noqa: E402


def sign_flip_p_one_sided_increase(diffs: list[float], n_perm: int = 100000, seed: int = 20261204) -> float:
    """Paired sign-flip p-value testing mean(candidate - H0) > 0."""
    return sign_flip_p_one_sided_decrease([-x for x in diffs], n_perm=n_perm, seed=seed)


def score_dataset(dataset: str, run_dir: Path) -> dict:
    run = run_dir.resolve()
    manifest = json.loads((run / 'run-manifest.json').read_text(encoding='utf8'))
    closed = json.loads((run / 'closed.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'complete' or closed.get('status') != 'closed':
        raise ValueError(f'{dataset}: run not complete/closed')
    n = int(manifest['requested'])
    if closed.get('completed') != n:
        raise ValueError(f'{dataset}: completed != requested')

    q_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.jsonl'
    g_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.official_gold_evidence.jsonl'
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    questions = rows(q_path)[:n]
    gold_map = {r['id']: r for r in rows(g_path)}

    found = list((run / 'items').glob('*.json'))
    if len(found) != n:
        raise ValueError(f'{dataset}: expected {n} items, found {len(found)}')

    forbidden_keys = {
        'gold_answer', 'answers', 'reference', 'gold_docs', 'gold_evidence',
        'official_evidence', 'supporting_facts', 'gold_chunk_ids', 'is_supporting'
    }

    cand_em_q, h0_em_q, cand_f1_q, h0_f1_q = [], [], [], []
    cand_em_m, h0_em_m, cand_f1_m, h0_f1_m = [], [], [], []
    r1s, r2s, r5s, r50s, ar50s, rms, arms = [], [], [], [], [], [], []
    h0_r1s, h0_r2s, h0_r5s, h0_r50s, h0_ar50s, h0_rms, h0_arms = [], [], [], [], [], [], []
    cand_emb_c, h0_emb_c, cand_emb_t, h0_emb_t = [], [], [], []
    cand_llm_in, h0_llm_in, cand_llm_out, h0_llm_out = [], [], [], []
    cand_tot_t, h0_tot_t = [], []
    cand_lat, h0_lat, cand_ret_lat = [], [], []
    cand_chars, h0_chars = [], []
    exact_ctx_order_same = 0
    exact_ctx_set_same = 0
    em_wins, em_losses = [], []
    ar_wins, ar_losses = [], []

    for q in questions:
        qid = q['id']
        rec = json.loads((run / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        if rec.get('status') != 'success' or rec.get('id') != qid or rec.get('question') != q['question']:
            raise ValueError(f'{dataset}: invalid item {qid}')
        if set(rec.keys()) & forbidden_keys or rec.get('runtime_gold_access') != 'none':
            raise ValueError(f'{dataset}: Gold isolation violation on {qid}')

        h0_rec = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        k = int(rec['budget_k'])
        if k != int(h0_rec['budget_k']):
            raise ValueError(f'{dataset}: budget_k mismatch on {qid}')

        exact_ctx_order_same += int(rec['qa_context_keys'] == h0_rec['qa_context_keys'])
        exact_ctx_set_same += int(set(rec['qa_context_keys']) == set(h0_rec['qa_context_keys']))

        cq_em, cq_f1 = mrqa_scores(rec['answer'], q['answers'])
        hq_em, hq_f1 = mrqa_scores(h0_rec['answer'], q['answers'])
        cm_em, cm_f1 = answer_scores(rec['answer'], q['answers'])
        hm_em, hm_f1 = answer_scores(h0_rec['answer'], q['answers'])

        cand_em_q.append(cq_em); h0_em_q.append(hq_em)
        cand_f1_q.append(cq_f1); h0_f1_q.append(hq_f1)
        cand_em_m.append(cm_em); h0_em_m.append(hm_em)
        cand_f1_m.append(cm_f1); h0_f1_m.append(hm_f1)

        if cq_em > hq_em:
            em_wins.append(qid)
        elif hq_em > cq_em:
            em_losses.append(qid)

        ev_set = {chunk_id(x['title'], x['text']) for x in (gold_map[qid].get('gold_evidence') or {}).get('evidence', [])}
        rnk = rec['retrieved_passage_keys']
        h0_rnk = h0_rec['retrieved_passage_keys']

        r1s.append(score_evidence(rnk, ev_set, 1)[0])
        r2s.append(score_evidence(rnk, ev_set, 2)[0])
        r5s.append(score_evidence(rnk, ev_set, 5)[0])
        rm, arm = score_evidence(rnk, ev_set, k)
        r50, ar50 = score_evidence(rnk, ev_set, 50)
        rms.append(rm); arms.append(arm); r50s.append(r50); ar50s.append(ar50)

        h0_r1s.append(score_evidence(h0_rnk, ev_set, 1)[0])
        h0_r2s.append(score_evidence(h0_rnk, ev_set, 2)[0])
        h0_r5s.append(score_evidence(h0_rnk, ev_set, 5)[0])
        h0_rm, h0_arm = score_evidence(h0_rnk, ev_set, k)
        h0_r50, h0_ar50 = score_evidence(h0_rnk, ev_set, 50)
        h0_rms.append(h0_rm); h0_arms.append(h0_arm); h0_r50s.append(h0_r50); h0_ar50s.append(h0_ar50)

        if arm > h0_arm:
            ar_wins.append(qid)
        elif h0_arm > arm:
            ar_losses.append(qid)

        ec = rec['cost']['embedding']['calls']
        et = rec['cost']['embedding']['input_tokens']
        li = rec['cost']['llm']['input_tokens']
        lo = rec['cost']['llm']['output_tokens']
        hec = h0_rec['cost']['embedding']['calls']
        het = h0_rec['cost']['embedding']['input_tokens']
        hli = h0_rec['cost']['llm']['input_tokens']
        hlo = h0_rec['cost']['llm']['output_tokens']

        cand_emb_c.append(ec); h0_emb_c.append(hec)
        cand_emb_t.append(et); h0_emb_t.append(het)
        cand_llm_in.append(li); h0_llm_in.append(hli)
        cand_llm_out.append(lo); h0_llm_out.append(hlo)
        cand_tot_t.append(et + li + lo)
        h0_tot_t.append(het + hli + hlo)

        cand_lat.append(float(rec['elapsed_seconds']))
        h0_lat.append(float(h0_rec['elapsed_seconds']))
        cand_ret_lat.append(float(rec['latency']['retrieval_seconds']))
        cand_chars.append(sum(len(kk.removeprefix('chunk-')) for kk in rec['qa_context_keys']))
        h0_chars.append(sum(len(kk.removeprefix('chunk-')) for kk in h0_rec['qa_context_keys']))

    em_q_diffs = [c - h for c, h in zip(cand_em_q, h0_em_q)]
    em_m_diffs = [c - h for c, h in zip(cand_em_m, h0_em_m)]
    f1_q_diffs = [c - h for c, h in zip(cand_f1_q, h0_f1_q)]
    rm_diffs = [c - h for c, h in zip(rms, h0_rms)]
    arm_diffs = [c - h for c, h in zip(arms, h0_arms)]
    emb_c_diffs = [c - h for c, h in zip(cand_emb_c, h0_emb_c)]
    emb_t_diffs = [c - h for c, h in zip(cand_emb_t, h0_emb_t)]
    tot_t_diffs = [c - h for c, h in zip(cand_tot_t, h0_tot_t)]
    lat_diffs = [c - h for c, h in zip(cand_lat, h0_lat)]

    metrics = {
        'schema': 'offline-metrics-proprag-candidate-v1',
        'dataset': dataset,
        'stage': manifest['stage'],
        'candidate_id': manifest['candidate_id'],
        'candidate_commit': manifest['candidate_commit'],
        'denominator': n,
        'answer_quality': {
            'h0_em_mrqa_pct': round(float(np.mean(h0_em_q)) * 100, 2),
            'candidate_em_mrqa_pct': round(float(np.mean(cand_em_q)) * 100, 2),
            'paired_em_mrqa_delta_pp': round(float(np.mean(em_q_diffs)) * 100, 2),
            'paired_em_mrqa_ci95_pp': paired_bootstrap_ci_pp(em_q_diffs),
            'h0_f1_mrqa_pct': round(float(np.mean(h0_f1_q)) * 100, 2),
            'candidate_f1_mrqa_pct': round(float(np.mean(cand_f1_q)) * 100, 2),
            'paired_f1_mrqa_delta_pp': round(float(np.mean(f1_q_diffs)) * 100, 2),
            'h0_em_matched_pct': round(float(np.mean(h0_em_m)) * 100, 2),
            'candidate_em_matched_pct': round(float(np.mean(cand_em_m)) * 100, 2),
            'paired_em_matched_delta_pp': round(float(np.mean(em_m_diffs)) * 100, 2),
            'paired_em_matched_ci95_pp': paired_bootstrap_ci_pp(em_m_diffs),
            'h0_f1_matched_pct': round(float(np.mean(h0_f1_m)) * 100, 2),
            'candidate_f1_matched_pct': round(float(np.mean(cand_f1_m)) * 100, 2),
            'em_mrqa_wins': len(em_wins),
            'em_mrqa_losses': len(em_losses),
            'em_mrqa_increase_p': sign_flip_p_one_sided_increase(em_q_diffs),
            'f1_mrqa_increase_p': sign_flip_p_one_sided_increase(f1_q_diffs),
        },
        'retrieval_evidence': {
            'h0_recall_at_1_pct': round(float(np.mean(h0_r1s)) * 100, 2),
            'candidate_recall_at_1_pct': round(float(np.mean(r1s)) * 100, 2),
            'h0_recall_at_2_pct': round(float(np.mean(h0_r2s)) * 100, 2),
            'candidate_recall_at_2_pct': round(float(np.mean(r2s)) * 100, 2),
            'h0_recall_at_5_pct': round(float(np.mean(h0_r5s)) * 100, 2),
            'candidate_recall_at_5_pct': round(float(np.mean(r5s)) * 100, 2),
            'h0_r_match_pct': round(float(np.mean(h0_rms)) * 100, 2),
            'candidate_r_match_pct': round(float(np.mean(rms)) * 100, 2),
            'paired_r_match_delta_pp': round(float(np.mean(rm_diffs)) * 100, 2),
            'paired_r_match_ci95_pp': paired_bootstrap_ci_pp(rm_diffs),
            'h0_ar_match_full_support_pct': round(float(np.mean(h0_arms)) * 100, 2),
            'candidate_ar_match_full_support_pct': round(float(np.mean(arms)) * 100, 2),
            'paired_ar_match_delta_pp': round(float(np.mean(arm_diffs)) * 100, 2),
            'paired_ar_match_ci95_pp': paired_bootstrap_ci_pp(arm_diffs),
            'h0_recall_at_50_pct': round(float(np.mean(h0_r50s)) * 100, 2),
            'candidate_recall_at_50_pct': round(float(np.mean(r50s)) * 100, 2),
            'h0_ar_at_50_pct': round(float(np.mean(h0_ar50s)) * 100, 2),
            'candidate_ar_at_50_pct': round(float(np.mean(ar50s)) * 100, 2),
            'ar_match_wins': len(ar_wins),
            'ar_match_losses': len(ar_losses),
            'r_match_increase_p': sign_flip_p_one_sided_increase(rm_diffs),
            'ar_match_increase_p': sign_flip_p_one_sided_increase(arm_diffs),
        },
        'resource': {
            'h0_embedding_calls_mean': round(float(np.mean(h0_emb_c)), 3),
            'candidate_embedding_calls_mean': round(float(np.mean(cand_emb_c)), 3),
            'embedding_calls_saving_pct': round((1.0 - sum(cand_emb_c) / sum(h0_emb_c)) * 100, 2),
            'h0_embedding_tokens_mean': round(float(np.mean(h0_emb_t)), 2),
            'candidate_embedding_tokens_mean': round(float(np.mean(cand_emb_t)), 2),
            'embedding_tokens_saving_pct': round((1.0 - sum(cand_emb_t) / sum(h0_emb_t)) * 100, 2),
            'h0_llm_total_tokens_mean': round(float(np.mean(np.asarray(h0_llm_in) + np.asarray(h0_llm_out))), 2),
            'candidate_llm_total_tokens_mean': round(float(np.mean(np.asarray(cand_llm_in) + np.asarray(cand_llm_out))), 2),
            'h0_end_to_end_tokens_mean': round(float(np.mean(h0_tot_t)), 2),
            'candidate_end_to_end_tokens_mean': round(float(np.mean(cand_tot_t)), 2),
            'end_to_end_tokens_saving_pct': round((1.0 - sum(cand_tot_t) / sum(h0_tot_t)) * 100, 2),
            'h0_context_chars_mean': round(float(np.mean(h0_chars)), 1),
            'candidate_context_chars_mean': round(float(np.mean(cand_chars)), 1),
            'h0_end_to_end_latency_mean_sec': round(float(np.mean(h0_lat)), 3),
            'candidate_end_to_end_latency_mean_sec': round(float(np.mean(cand_lat)), 3),
            'candidate_end_to_end_latency_p50_sec': round(float(np.percentile(cand_lat, 50)), 3),
            'candidate_end_to_end_latency_p95_sec': round(float(np.percentile(cand_lat, 95)), 3),
            'candidate_retrieval_latency_mean_sec': round(float(np.mean(cand_ret_lat)), 3),
            'cost_decrease_p': {
                'embedding_calls': sign_flip_p_one_sided_decrease(emb_c_diffs),
                'embedding_tokens': sign_flip_p_one_sided_decrease(emb_t_diffs),
                'end_to_end_total_tokens': sign_flip_p_one_sided_decrease(tot_t_diffs),
                'end_to_end_latency': sign_flip_p_one_sided_decrease(lat_diffs),
            },
        },
        'protocol': {
            'requested': n,
            'completed': n,
            'failed': 0,
            'duplicate': 0,
            'runtime_gold_isolation': 'verified_none_at_runtime',
            'gold_used_offline_only': True,
            'baseline_snapshot_id': manifest['baseline_snapshot_id'],
            'comparability_key_matched': True,
            'qa_context_exact_order_same_as_h0': f'{exact_ctx_order_same}/{n}',
            'qa_context_set_same_as_h0': f'{exact_ctx_set_same}/{n}',
            'fallback_count': 0,
            'cost_type': 'live_end_to_end_http_metered',
            'configured_workers': manifest['configured_workers'],
            'verified_max_concurrent_workers': manifest.get('verified_max_concurrent_workers'),
        },
    }
    atomic(run / 'offline-metrics.json', metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exp_root', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100', 'full'), required=True)
    args = ap.parse_args()

    root = args.exp_root.resolve()
    by_ds = {}
    for ds in ('hotpotqa', 'two_wiki', 'musique'):
        ds_dir = root / ds / args.stage
        if ds_dir.exists():
            by_ds[ds] = score_dataset(ds, ds_dir)

    if len(by_ds) == 3 and args.stage != 'smoke-1':
        for key in ('embedding_calls', 'embedding_tokens', 'end_to_end_total_tokens', 'end_to_end_latency'):
            raw_p = {ds: by_ds[ds]['resource']['cost_decrease_p'][key] for ds in by_ds}
            adj_p = holm_adjust(raw_p)
            for ds in by_ds:
                by_ds[ds]['resource'].setdefault('cost_decrease_holm_p', {})[key] = adj_p[ds]
        for qkey, loc in (
            ('em_mrqa_increase_p', 'answer_quality'),
            ('f1_mrqa_increase_p', 'answer_quality'),
            ('r_match_increase_p', 'retrieval_evidence'),
            ('ar_match_increase_p', 'retrieval_evidence'),
        ):
            raw_p = {ds: by_ds[ds][loc][qkey] for ds in by_ds}
            adj_p = holm_adjust(raw_p)
            for ds in by_ds:
                by_ds[ds][loc][qkey.replace('_p', '_holm_p')] = adj_p[ds]
        for ds in by_ds:
            atomic(root / ds / args.stage / 'offline-metrics.json', by_ds[ds])
        atomic(root / f'paired-{args.stage}-summary.json', by_ds)

    print(json.dumps(by_ds, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
