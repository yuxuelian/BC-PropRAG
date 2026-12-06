#!/usr/bin/env python3
"""Stage 1 offline audit for 2026-12-06 review fixes:
- T1.1 (P0-02): Strict nested Oracle chain over full P_tail (ranks 6..50)
- T1.2 (P0-03): Sole-path-carrier protection 5-metric diagnostic (AB vs B_no_sole_only)
- T1.3 (P1-05): Full-sample degradation rate DR_all & net gain rate NGR
- T1.4 (P1-06, P2-08, P2-16): Corpus overlap (seed42 vs seed43), latency table for all 12 methods, case study details
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import has_phrase, norm_t, title_of  # noqa: E402
from run_seed43_all_review_fixes import build_prompt  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, seed43_queries  # noqa: E402
from run_seed43_final_audit import get_victims, key_to_para_id, load_gold_para_and_ans, norm_para  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402
from score_embedding_reuse_causal import holm_adjust, mrqa_scores  # noqa: E402

RES_ROOT = ROOT / 'experiment/experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2/3128f9d-20261204'
R2_FIXES = RES_ROOT / 'seed43-r2-fixes'
FIX_ROOT = RES_ROOT / 'seed43-review-fixes'
FINAL_AUDIT = RES_ROOT / 'seed43-final-audit'
P1_SENS = RES_ROOT / 'seed43-p1-sensitivity'
R5_SPLIT = RES_ROOT / 'seed43-r5-protection-split'
HIPPO_RUN_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/runs/20261202-612eca3-seed43'
OUT_DIR = RES_ROOT / 'seed43-20261206-audit'
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOK_PATH = '/home/kaibo/old-2t/model-service/models/Qwen3.5-9B-AWQ-4bit'
tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)


def tok_count(prompt: str) -> int:
    return len(tok.encode(prompt, add_special_tokens=True))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact binomial p-value
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def load_arm_recs(base: Path, ds: str, arm: str, items: list[dict]) -> dict[str, dict]:
    d = base / ds / arm / 'full/items'
    return {it['id']: json.loads((d / f"{it['id']}.json").read_text()) for it in items}


def main() -> None:
    report: dict = {'t1_1_oracle_full_tail': {}, 't1_2_sole_carrier_diag': {}, 't1_3_dr_ngr': {}, 't1_4_corpus_overlap': {}, 't1_4_latency_table': {}}

    # ---- T1.1: Strict nested Oracle over full P_tail (ranks 6..50) ----
    # ---- T1.2: Sole-path-carrier protection 5-metric diagnostic ----
    pooled_t12 = {
        'evicted_sole_total': 0,
        'evicted_sole_gold': 0,
        'blocked_total': 0,
        'blocked_brought_gold': 0,
        'blocked_achieved_ac': 0,
        'blocked_em_0_to_1': 0,
        'blocked_em_1_to_0': 0,
        'same_swap_n': 0,
        'same_swap_ab_deg': 0,
        'same_swap_nosole_deg': 0,
        'em_ab_wins': 0,
        'em_nosole_wins': 0,
        'ac_ab_wins': 0,
        'ac_nosole_wins': 0,
        'paths_total': 0,
        'paths_cov_A': 0,
        'paths_cov_AB': 0,
        'paths_cov_nosole': 0,
    }

    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        a_recs = load_arm_recs(BASE_2X2, ds, 'A', items)
        ab_recs = load_arm_recs(BASE_2X2, ds, 'AB', items)
        nosole_recs = load_arm_recs(R5_SPLIT, ds, 'B_no_sole_only', items)

        # T1.1
        n = len(items)
        c_a = c_ab = c_o50 = c_oswap = c_oprot = c_obud = 0
        violations = 0
        for it in items:
            qid = it['id']
            q = it['question']
            _, g_pids = gold_map[qid]
            ra = a_recs[qid]
            rab = ab_recs[qid]
            ranking = ra['retrieved_passage_keys'][:50]
            ctx0 = ranking[:5]
            pool = ranking[5:]  # FULL P_tail (ranks 6..50)
            paths = ra.get('retrieval', {}).get('paths', [])

            ac_a = int(g_pids.issubset({key_to_para_id(k) for k in ctx0}))
            ac_ab = int(g_pids.issubset({key_to_para_id(k) for k in rab['qa_context_keys']}))
            ac_50 = int(g_pids.issubset({key_to_para_id(k) for k in ranking}))
            c_a += ac_a
            c_ab += ac_ab
            c_o50 += ac_50

            if ac_a:
                oswap = oprot = obud = 1
            else:
                # Check if any single-slot replacement in full P_tail achieves AC@5
                oswap = oprot = obud = 0
                victims = set(get_victims(ctx0, q, paths, sources, use_unique=True))
                t0_tok = None
                for p in pool:
                    p_pid = key_to_para_id(p)
                    if p_pid not in g_pids:
                        continue
                    for i in range(5):
                        new_ctx = list(ctx0)
                        new_ctx[i] = p
                        if g_pids.issubset({key_to_para_id(k) for k in new_ctx}):
                            oswap = 1
                            if i in victims:
                                oprot = 1
                                if t0_tok is None:
                                    t0_tok = tok_count(build_prompt(q, ctx0))
                                if tok_count(build_prompt(q, new_ctx)) <= t0_tok:
                                    obud = 1
                                    break
                    if obud:
                        break
            c_oswap += oswap
            c_oprot += oprot
            c_obud += obud
            if not (ac_50 >= oswap >= oprot >= obud >= ac_ab):
                violations += 1

        realization = (c_ab - c_a) / (c_obud - c_a) * 100.0 if c_obud > c_a else 0.0
        report['t1_1_oracle_full_tail'][ds] = {
            'n': n,
            'AC_A': round(c_a / n * 100, 2),
            'AC_AB': round(c_ab / n * 100, 2),
            'Oracle_50': round(c_o50 / n * 100, 2),
            'Oracle_Swap_full': round(c_oswap / n * 100, 2),
            'Oracle_Prot_full': round(c_oprot / n * 100, 2),
            'Oracle_Bud_full': round(c_obud / n * 100, 2),
            'realization_pct': round(realization, 2),
            'nesting_violations': violations,
        }

        # T1.2
        ds_t12 = {
            'evicted_sole_total': 0,
            'evicted_sole_gold': 0,
            'blocked_total': 0,
            'blocked_brought_gold': 0,
            'blocked_achieved_ac': 0,
            'blocked_em_0_to_1': 0,
            'blocked_em_1_to_0': 0,
            'same_swap_n': 0,
            'same_swap_ab_deg': 0,
            'same_swap_nosole_deg': 0,
            'em_ab_wins': 0,
            'em_nosole_wins': 0,
            'ac_ab_wins': 0,
            'ac_nosole_wins': 0,
            'paths_total': 0,
            'paths_cov_A': 0,
            'paths_cov_AB': 0,
            'paths_cov_nosole': 0,
        }
        for it in items:
            qid = it['id']
            ans, g_pids = gold_map[qid]
            ra = a_recs[qid]
            rab = ab_recs[qid]
            rns = nosole_recs[qid]

            ctx0 = ra['retrieved_passage_keys'][:5]
            ctx_ab = rab['qa_context_keys']
            ctx_ns = rns['qa_context_keys']
            paths = ra.get('retrieval', {}).get('paths', [])[:5]

            em_a = int(mrqa_scores(ra['answer'], ans)[0] > 0.5)
            em_ab = int(mrqa_scores(rab['answer'], ans)[0] > 0.5)
            em_ns = int(mrqa_scores(rns['answer'], ans)[0] > 0.5)

            ac_ab = int(g_pids.issubset({key_to_para_id(k) for k in ctx_ab}))
            ac_ns = int(g_pids.issubset({key_to_para_id(k) for k in ctx_ns}))

            if em_ab == 1 and em_ns == 0:
                ds_t12['em_ab_wins'] += 1
            elif em_ab == 0 and em_ns == 1:
                ds_t12['em_nosole_wins'] += 1
            if ac_ab == 1 and ac_ns == 0:
                ds_t12['ac_ab_wins'] += 1
            elif ac_ab == 0 and ac_ns == 1:
                ds_t12['ac_nosole_wins'] += 1

            # Sole carriers in ctx0
            ctx0_set = set(ctx0)
            sole: set[str] = set()
            for path in paths:
                pks = path.get('proposition_keys', [])
                if pks:
                    ds_t12['paths_total'] += 1
                    if all(bool(ctx0_set & sources.get(pk, set())) for pk in pks):
                        ds_t12['paths_cov_A'] += 1
                    if all(bool(set(ctx_ab) & sources.get(pk, set())) for pk in pks):
                        ds_t12['paths_cov_AB'] += 1
                    if all(bool(set(ctx_ns) & sources.get(pk, set())) for pk in pks):
                        ds_t12['paths_cov_nosole'] += 1
                for pk in pks:
                    c = ctx0_set & sources.get(pk, set())
                    if len(c) == 1:
                        sole.update(c)

            swapped_ab = (ctx_ab != ctx0)
            swapped_ns = (ctx_ns != ctx0)

            if swapped_ns:
                evicted_ns = [k for k in ctx0 if k not in set(ctx_ns)]
                added_ns = [k for k in ctx_ns if k not in ctx0_set]
                for ek in evicted_ns:
                    if ek in sole:
                        ds_t12['evicted_sole_total'] += 1
                        if key_to_para_id(ek) in g_pids:
                            ds_t12['evicted_sole_gold'] += 1
                if not swapped_ab:
                    ds_t12['blocked_total'] += 1
                    if added_ns and key_to_para_id(added_ns[0]) in g_pids:
                        ds_t12['blocked_brought_gold'] += 1
                    if ac_ns == 1 and ac_ab == 0:
                        ds_t12['blocked_achieved_ac'] += 1
                    if em_a == 0 and em_ns == 1:
                        ds_t12['blocked_em_0_to_1'] += 1
                    if em_a == 1 and em_ns == 0:
                        ds_t12['blocked_em_1_to_0'] += 1

            if swapped_ab and swapped_ns:
                ds_t12['same_swap_n'] += 1
                if em_a == 1 and em_ab == 0:
                    ds_t12['same_swap_ab_deg'] += 1
                if em_a == 1 and em_ns == 0:
                    ds_t12['same_swap_nosole_deg'] += 1

        ds_t12['em_mcnemar_p'] = mcnemar_exact(ds_t12['em_ab_wins'], ds_t12['em_nosole_wins'])
        ds_t12['ac_mcnemar_p'] = mcnemar_exact(ds_t12['ac_ab_wins'], ds_t12['ac_nosole_wins'])
        ds_t12['path_cov_A_pct'] = round(ds_t12['paths_cov_A'] / max(1, ds_t12['paths_total']) * 100, 2)
        ds_t12['path_cov_AB_pct'] = round(ds_t12['paths_cov_AB'] / max(1, ds_t12['paths_total']) * 100, 2)
        ds_t12['path_cov_nosole_pct'] = round(ds_t12['paths_cov_nosole'] / max(1, ds_t12['paths_total']) * 100, 2)
        report['t1_2_sole_carrier_diag'][ds] = ds_t12
        for k in pooled_t12:
            pooled_t12[k] += ds_t12[k]

    pooled_t12['em_mcnemar_p'] = mcnemar_exact(pooled_t12['em_ab_wins'], pooled_t12['em_nosole_wins'])
    pooled_t12['ac_mcnemar_p'] = mcnemar_exact(pooled_t12['ac_ab_wins'], pooled_t12['ac_nosole_wins'])
    pooled_t12['path_cov_A_pct'] = round(pooled_t12['paths_cov_A'] / max(1, pooled_t12['paths_total']) * 100, 2)
    pooled_t12['path_cov_AB_pct'] = round(pooled_t12['paths_cov_AB'] / max(1, pooled_t12['paths_total']) * 100, 2)
    pooled_t12['path_cov_nosole_pct'] = round(pooled_t12['paths_cov_nosole'] / max(1, pooled_t12['paths_total']) * 100, 2)
    pooled_t12['same_swap_ab_deg_pct'] = round(pooled_t12['same_swap_ab_deg'] / max(1, pooled_t12['same_swap_n']) * 100, 2)
    pooled_t12['same_swap_nosole_deg_pct'] = round(pooled_t12['same_swap_nosole_deg'] / max(1, pooled_t12['same_swap_n']) * 100, 2)
    report['t1_2_sole_carrier_diag']['pooled'] = pooled_t12

    # ---- T1.3: DR_all & NGR for r=0,1,2,3 and Table 5 ablations ----
    r_arm_map = [
        ('r0_B_no_rank', FIX_ROOT, 'B_no_rank'),
        ('r1_W20_r1', P1_SENS, 'W20_r1'),
        ('r2_W20_r2', P1_SENS, 'W20_r2'),
        ('r3_AB', BASE_2X2, 'AB'),
        ('B_no_sole_only', R5_SPLIT, 'B_no_sole_only'),
        ('B_no_anchor_prot', R5_SPLIT, 'B_no_anchor_prot'),
        ('B_no_unique', FIX_ROOT, 'B_no_unique'),
        ('B_no_tokguard', FIX_ROOT, 'B_no_tokguard'),
    ]
    for label, base_dir, arm_name in r_arm_map:
        n_tot = sw = w2c = c2w = 0
        for ds in DATASETS:
            items = seed43_queries(ds, 1000)
            docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
            corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
            gold_map = load_gold_para_and_ans(ds, corpus_pids)
            a_recs = load_arm_recs(BASE_2X2, ds, 'A', items)
            t_recs = load_arm_recs(base_dir, ds, arm_name, items)
            for it in items:
                qid = it['id']
                ans, _ = gold_map[qid]
                ra = a_recs[qid]
                rt = t_recs[qid]
                n_tot += 1
                if rt['qa_context_keys'] != ra['retrieved_passage_keys'][:5]:
                    sw += 1
                ea = int(mrqa_scores(ra['answer'], ans)[0] > 0.5)
                et = int(mrqa_scores(rt['answer'], ans)[0] > 0.5)
                if ea == 0 and et == 1:
                    w2c += 1
                elif ea == 1 and et == 0:
                    c2w += 1
        report['t1_3_dr_ngr'][label] = {
            'N': n_tot,
            'swapped': sw,
            'w2c': w2c,
            'c2w': c2w,
            'net': w2c - c2w,
            'DR_cond_pct': round(c2w / max(1, sw) * 100, 2),
            'DR_all_pct': round(c2w / n_tot * 100, 2),
            'NGR_pct': round((w2c - c2w) / n_tot * 100, 2),
        }

    # ---- T1.4a: Corpus overlap between seed=42 (02_indexs) and seed=43 (02_indexs_seed43) ----
    s42_root = ROOT / 'experiment/shared/02_indexs'
    for ds in DATASETS:
        p42 = s42_root / ds / 'openie_results_prop_rag_shared.json'
        p43 = SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json'
        if p42.exists() and p43.exists():
            d42 = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in json.loads(p42.read_text())['docs']}
            d43 = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in json.loads(p43.read_text())['docs']}
            inter = len(d42 & d43)
            report['t1_4_corpus_overlap'][ds] = {
                'seed42_passages': len(d42),
                'seed43_passages': len(d43),
                'overlap_passages': inter,
                'overlap_pct_of_seed43': round(inter / max(1, len(d43)) * 100, 2),
            }

    # ---- T1.4b: Exact latency table for all 12 methods ----
    lat_arms = [
        ('DenseRAG', FIX_ROOT, 'DenseRAG'),
        ('DenseRAG+AnchorSwap', FINAL_AUDIT, 'DenseRAG_AnchorSwap'),
        ('PropRAG+MMR', FIX_ROOT, 'PropRAG_MMR'),
        ('HippoRAG2', FIX_ROOT, 'HippoRAG2'),
        ('A+Budgeted-MMR(0.5)', R2_FIXES, 'A_BudgetedMMR_05'),
        ('A+Budgeted-MMR(0.7)', R2_FIXES, 'A_BudgetedMMR_07'),
        ('A+Slot-MMR(0.5)', FINAL_AUDIT, 'SlotMMR_05'),
        ('A+Slot-MMR(0.7)', FINAL_AUDIT, 'SlotMMR_07'),
        ('H0', BASE_2X2, 'H0'),
        ('A', BASE_2X2, 'A'),
        ('B', BASE_2X2, 'B'),
        ('AB', BASE_2X2, 'AB'),
    ]
    for name, bdir, arm_n in lat_arms:
        row = {}
        vals = []
        for ds in DATASETS:
            d = bdir / ds / arm_n / 'full/items'
            if not d.exists():
                row[ds] = None
                continue
            ts = []
            for p in d.glob('*.json'):
                rec = json.loads(p.read_text())
                lat = rec.get('latency', {})
                t = lat.get('end_to_end_seconds')
                if t is None:
                    t = lat.get('retrieval_seconds', 0.0) + lat.get('qa_seconds', lat.get('llm_seconds', 0.0))
                ts.append(float(t))
            m = round(float(np.mean(ts)), 3)
            row[ds] = m
            vals.append(m)
        row['macro'] = round(float(np.mean(vals)), 3) if len(vals) == 3 else None
        report['t1_4_latency_table'][name] = row

    atomic(OUT_DIR / 'stage1_offline_audit.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
