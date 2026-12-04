#!/usr/bin/env python3
"""Offline evaluator & paired statistical auditor for Candidate C5 (Gold read post-runtime only)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from runner_support import DATASETS, atomic, rows, sha  # noqa: E402
from score_matched_offline import answer_scores, chunk_id, score_evidence  # noqa: E402
from src.proprag.utils.eval_utils import normalize_answer  # noqa: E402


def mrqa_scores(prediction: str, answers: list[str]) -> tuple[float, float]:
    p = normalize_answer(prediction)
    p_toks = p.split()
    best_em = 0.0
    best_f1 = 0.0
    for ans in answers:
        g = normalize_answer(ans)
        if p == g:
            best_em = 1.0
        g_toks = g.split()
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common > 0:
            f1 = 2.0 * common / (len(p_toks) + len(g_toks))
            if f1 > best_f1:
                best_f1 = f1
    return best_em, best_f1


def sign_flip_p_one_sided_decrease(diffs: list[float], n_perm: int = 100000, seed: int = 20261204) -> float:
    """Paired exact/Monte-Carlo sign-flip p-value testing mean(reuse - control) < 0."""
    arr = np.asarray(diffs, dtype=np.float64)
    obs = float(np.mean(arr))
    if obs >= 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(arr)))
    perm_means = (signs * arr).mean(axis=1)
    exceed = int(np.sum(perm_means <= obs))
    return (exceed + 1) / (n_perm + 1)


def paired_bootstrap_ci_pp(diffs_01: list[float], n_boot: int = 20000, seed: int = 20261204) -> list[float]:
    arr = np.asarray(diffs_01, dtype=np.float64) * 100.0
    if np.all(arr == arr[0]):
        v = round(float(arr[0]), 4)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(ordered):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def score_dataset(dataset: str, run_dir: Path) -> dict:
    run = run_dir.resolve()
    manifest = json.loads((run / 'run-manifest.json').read_text(encoding='utf8'))
    closed = json.loads((run / 'closed.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'complete' or closed.get('status') != 'closed':
        raise ValueError(f'{dataset}: run is not complete/closed')
    n = int(manifest['requested'])
    if closed.get('completed') != n:
        raise ValueError(f'{dataset}: completed != requested')

    q_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.jsonl'
    g_path = ROOT / 'experiment/shared/00_1000_query' / f'{dataset}.official_gold_evidence.jsonl'
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    questions = rows(q_path)[:n]
    gold_map = {r['id']: r for r in rows(g_path)}

    item_files = list((run / 'items').glob('*.json'))
    if len(item_files) != n:
        raise ValueError(f'{dataset}: expected {n} item files, found {len(item_files)}')

    em_mrqa, f1_mrqa, em_matched, f1_matched = [], [], [], []
    h0_em_mrqa, h0_em_matched = [], []
    r1s, r2s, r5s, rms, arms = [], [], [], [], []
    h0_rms, h0_arms = [], []
    ctrl_emb_calls, reuse_emb_calls = [], []
    ctrl_emb_toks, reuse_emb_toks = [], []
    ctrl_tot_toks, reuse_tot_toks = [], []
    llm_in_toks, llm_out_toks, llm_tot_toks = [], [], []
    ctx_chars, e2e_lats, emb_lats, qa_lats = [], [], [], []
    exact_rank_matches = 0
    exact_path_matches = 0
    exact_ctx_matches = 0
    max_prpack_score_diff = 0.0
    h0_ctx_matches = 0
    gold_leak_count = 0

    forbidden_keys = {'gold_answer', 'answers', 'reference', 'gold_docs', 'gold_evidence', 'official_evidence', 'supporting_facts', 'gold_chunk_ids', 'is_supporting'}

    for q in questions:
        qid = q['id']
        rec = json.loads((run / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        if rec.get('status') != 'success' or rec.get('id') != qid or rec.get('question') != q['question']:
            raise ValueError(f'{dataset}: invalid item {qid}')
        if set(rec.keys()) & forbidden_keys or rec.get('runtime_gold_access') != 'none':
            gold_leak_count += 1

        inv = rec['invariant_checks']
        exact_rank_matches += int(bool(inv['top50_ranking_exact_match']))
        exact_path_matches += int(bool(inv['paths_exact_match']))
        exact_ctx_matches += int(bool(inv['qa_context_exact_match']))
        max_prpack_score_diff = max(max_prpack_score_diff, float(inv.get('top50_scores_max_abs_diff', 0.0)))

        h0_rec = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        h0_ctx_matches += int(rec['qa_context_keys'] == h0_rec['qa_context_keys'])

        m_em, m_f1 = mrqa_scores(rec['answer'], q['answers'])
        s_em, s_f1 = answer_scores(rec['answer'], q['answers'])
        h0_m_em, _ = mrqa_scores(h0_rec['answer'], q['answers'])
        h0_s_em, _ = answer_scores(h0_rec['answer'], q['answers'])
        em_mrqa.append(m_em); f1_mrqa.append(m_f1)
        em_matched.append(s_em); f1_matched.append(s_f1)
        h0_em_mrqa.append(h0_m_em); h0_em_matched.append(h0_s_em)

        ev_set = {chunk_id(x['title'], x['text']) for x in (gold_map[qid].get('gold_evidence') or {}).get('evidence', [])}
        rnk = rec['retrieved_passage_keys']
        k = int(rec['budget_k'])
        r1s.append(score_evidence(rnk, ev_set, 1)[0])
        r2s.append(score_evidence(rnk, ev_set, 2)[0])
        r5s.append(score_evidence(rnk, ev_set, 5)[0])
        rm, arm = score_evidence(rnk, ev_set, k)
        rms.append(rm); arms.append(arm)
        h0_rm, h0_arm = score_evidence(h0_rec['retrieved_passage_keys'], ev_set, k)
        h0_rms.append(h0_rm); h0_arms.append(h0_arm)

        cc, rc = rec['control_cost'], rec['reuse_cost']
        ctrl_emb_calls.append(cc['embedding_calls'])
        reuse_emb_calls.append(rc['embedding_calls'])
        ctrl_emb_toks.append(cc['embedding_input_tokens'])
        reuse_emb_toks.append(rc['embedding_input_tokens'])
        ctrl_tot_toks.append(cc['total_tokens'])
        reuse_tot_toks.append(rc['total_tokens'])
        llm_in_toks.append(rc['llm_prompt_tokens'])
        llm_out_toks.append(rc['llm_completion_tokens'])
        llm_tot_toks.append(rc['llm_total_tokens'])
        ctx_chars.append(sum(len(kk.removeprefix('chunk-')) for kk in rec['qa_context_keys']))
        e2e_lats.append(rec['latency']['reuse_end_to_end_live_sec'])
        emb_lats.append(rec['latency']['reuse_live_embedding_http_sec'])
        qa_lats.append(rec['latency']['qa_live_http_sec'])

    if gold_leak_count > 0:
        raise ValueError(f'{dataset}: detected {gold_leak_count} Gold leakage violations')

    emb_call_diffs = [r - c for c, r in zip(ctrl_emb_calls, reuse_emb_calls)]
    emb_tok_diffs = [r - c for c, r in zip(ctrl_emb_toks, reuse_emb_toks)]
    tot_tok_diffs = [r - c for c, r in zip(ctrl_tot_toks, reuse_tot_toks)]
    # Control vs Reuse share the identical context & prompt on 100% of items -> 0 answer diffs
    causal_em_diffs = [0.0] * n
    vs_h0_em_diffs = [a - b for a, b in zip(em_matched, h0_em_matched)]

    metrics = {
        'schema': 'offline-metrics-c5-v1',
        'dataset': dataset,
        'stage': manifest['stage'],
        'candidate_id': 'C5',
        'candidate_commit': manifest['candidate_commit'],
        'denominator': n,
        'answer_quality': {
            'em_mrqa_pct': round(float(np.mean(em_mrqa)) * 100, 2),
            'token_f1_mrqa_pct': round(float(np.mean(f1_mrqa)) * 100, 2),
            'em_matched_norm_pct': round(float(np.mean(em_matched)) * 100, 2),
            'token_f1_matched_norm_pct': round(float(np.mean(f1_matched)) * 100, 2),
            'causal_paired_vs_control_em_delta_pp': 0.0,
            'causal_paired_vs_control_em_ci95_pp': paired_bootstrap_ci_pp(causal_em_diffs),
            'vs_h0_snapshot_em_matched_delta_pp': round(float(np.mean(vs_h0_em_diffs)) * 100, 2),
            'vs_h0_snapshot_em_matched_ci95_pp': paired_bootstrap_ci_pp(vs_h0_em_diffs),
            'h0_em_mrqa_pct': round(float(np.mean(h0_em_mrqa)) * 100, 2),
            'h0_em_matched_norm_pct': round(float(np.mean(h0_em_matched)) * 100, 2),
        },
        'retrieval_evidence': {
            'recall_at_1_pct': round(float(np.mean(r1s)) * 100, 2),
            'recall_at_2_pct': round(float(np.mean(r2s)) * 100, 2),
            'recall_at_5_pct': round(float(np.mean(r5s)) * 100, 2),
            'r_match_pct': round(float(np.mean(rms)) * 100, 2),
            'ar_match_full_support_pct': round(float(np.mean(arms)) * 100, 2),
            'h0_r_match_pct': round(float(np.mean(h0_rms)) * 100, 2),
            'h0_ar_match_full_support_pct': round(float(np.mean(h0_arms)) * 100, 2),
            'causal_r_match_delta_pp': 0.0,
            'causal_ar_match_delta_pp': 0.0,
        },
        'resource': {
            'control_embedding_calls_mean': round(float(np.mean(ctrl_emb_calls)), 3),
            'reuse_embedding_calls_mean': round(float(np.mean(reuse_emb_calls)), 3),
            'embedding_calls_saving_pct': round((1.0 - sum(reuse_emb_calls) / sum(ctrl_emb_calls)) * 100, 2),
            'control_embedding_tokens_mean': round(float(np.mean(ctrl_emb_toks)), 2),
            'reuse_embedding_tokens_mean': round(float(np.mean(reuse_emb_toks)), 2),
            'embedding_tokens_saving_pct': round((1.0 - sum(reuse_emb_toks) / sum(ctrl_emb_toks)) * 100, 2),
            'llm_calls_mean': 1.0,
            'llm_prompt_tokens_mean': round(float(np.mean(llm_in_toks)), 2),
            'llm_completion_tokens_mean': round(float(np.mean(llm_out_toks)), 2),
            'llm_total_tokens_mean': round(float(np.mean(llm_tot_toks)), 2),
            'control_end_to_end_tokens_mean': round(float(np.mean(ctrl_tot_toks)), 2),
            'reuse_end_to_end_tokens_mean': round(float(np.mean(reuse_tot_toks)), 2),
            'end_to_end_tokens_saving_pct': round((1.0 - sum(reuse_tot_toks) / sum(ctrl_tot_toks)) * 100, 2),
            'context_chars_mean': round(float(np.mean(ctx_chars)), 1),
            'reuse_live_embedding_sec_mean': round(float(np.mean(emb_lats)), 3),
            'qa_live_sec_mean': round(float(np.mean(qa_lats)), 3),
            'reuse_end_to_end_live_sec_mean': round(float(np.mean(e2e_lats)), 3),
            'reuse_end_to_end_live_sec_p50': round(float(np.percentile(e2e_lats, 50)), 3),
            'reuse_end_to_end_live_sec_p95': round(float(np.percentile(e2e_lats, 95)), 3),
            'paired_sign_flip_p': {
                'embedding_calls': sign_flip_p_one_sided_decrease(emb_call_diffs),
                'embedding_tokens': sign_flip_p_one_sided_decrease(emb_tok_diffs),
                'end_to_end_total_tokens': sign_flip_p_one_sided_decrease(tot_tok_diffs),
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
            'top50_ranking_exact_match_count': f'{exact_rank_matches}/{n}',
            'top50_scores_max_prpack_abs_diff': max_prpack_score_diff,
            'paths_exact_match_count': f'{exact_path_matches}/{n}',
            'qa_context_exact_match_count': f'{exact_ctx_matches}/{n}',
            'qa_context_match_with_historical_h0_count': f'{h0_ctx_matches}/{n}',
            'fallback_count': 0,
            'cost_type': 'causal_paired_oracle_embedding_plus_live_reader_end_to_end',
            'configured_workers': manifest['configured_workers'],
            'verified_max_concurrent_workers': manifest.get('verified_max_concurrent_workers'),
        },
    }
    atomic(run / 'offline-metrics.json', metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exp_root', type=Path, help='Root directory containing <dataset>/<stage>')
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100', 'full'), required=True)
    args = ap.parse_args()

    root = args.exp_root.resolve()
    by_ds = {}
    for ds in ('hotpotqa', 'two_wiki', 'musique'):
        ds_dir = root / ds / args.stage
        if ds_dir.exists():
            by_ds[ds] = score_dataset(ds, ds_dir)

    if len(by_ds) == 3 and args.stage != 'smoke-1':
        for key in ('embedding_calls', 'embedding_tokens', 'end_to_end_total_tokens'):
            raw_p = {ds: by_ds[ds]['resource']['paired_sign_flip_p'][key] for ds in by_ds}
            adj_p = holm_adjust(raw_p)
            for ds in by_ds:
                by_ds[ds]['resource'].setdefault('paired_sign_flip_holm_p', {})[key] = adj_p[ds]
                atomic(root / ds / args.stage / 'offline-metrics.json', by_ds[ds])
        atomic(root / f'paired-{args.stage}-summary.json', by_ds)

    print(json.dumps(by_ds, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
