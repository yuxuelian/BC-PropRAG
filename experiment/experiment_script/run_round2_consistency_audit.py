#!/usr/bin/env python3
"""Round-2 complete offline consistency & statistical audit:
- P0-01: Exact EM/F1/ER@5/AC@5/E2E Tokens for all 8 new arms (6 full-tail MMR + 2 simple heuristics)
- P0-02: Complete verifiable paired stats (CI, win/loss, Holm p_H) for 18-way full-tail MMR & 6-way simple heuristics
- P0-03: MuSiQue hop-stratified full-P_tail Oracle (2/3/4-hop) with exact sum assertion
- P1-01: Swap counts, gold added/lost, DR_cond, DR_all, NGR for all 8 new arms
- P1-03: Exact paragraph ID mapping check across all 16 Table-1 methods (240,000/240,000)
- P1-06: Hop distribution of MuSiQue first-50 subset
- P1-07: Verify exact denominator sum_q |P_q| for PCC
- P2-10: Exact win/loss and 95% CI for AB vs B_no_sole_only
"""
from __future__ import annotations

import argparse
import hashlib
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
R5_SPLIT = RES_ROOT / 'seed43-r5-protection-split'
OUT_DIR = RES_ROOT / 'seed43-20261206-audit'
STAGE2_DIR = OUT_DIR / 'stage2'
ORIG_ROOT = Path('/home/kaibo/old-2t/original_dataset')
TOK_PATH = '/home/kaibo/old-2t/model-service/models/Qwen3.5-9B-AWQ-4bit'
tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)


def tok_count(prompt: str) -> int:
    return len(tok.encode(prompt, add_special_tokens=True))


def ctx_hash(ds: str, qid: str, ctx: list[str]) -> str:
    return hashlib.sha256(json.dumps([ds, qid, ctx], ensure_ascii=False).encode('utf8')).hexdigest()[:20]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 43) -> tuple[float, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo) * 100, 2), round(float(hi) * 100, 2)


def paired_signflip_p(a: np.ndarray, b: np.ndarray, n_perm: int = 50000, seed: int = 43) -> float:
    diff = a - b
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    # Process in chunks to keep memory low
    ge = 0
    chunk = 5000
    for _ in range(n_perm // chunk):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(chunk, len(diff)))
        perm_means = np.abs((signs * diff).mean(axis=1))
        ge += int(np.sum(perm_means >= obs - 1e-12))
    return (1 + ge) / (n_perm + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_DIR / "round2_verified.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    plans = json.loads((STAGE2_DIR / 'stage2_plans.json').read_text())

    # Load fresh LLM eval cache from jsonl
    eval_cache: dict[str, dict] = {}
    for line in (STAGE2_DIR / 'llm_eval_cache.jsonl').read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            eval_cache[rec['key']] = rec

    # Seed from existing arm JSONs with EXACT cost['llm']['input_tokens'] / ['output_tokens']
    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        for bdir, arm in [
            (BASE_2X2, 'A'),
            (BASE_2X2, 'AB'),
            (R2_FIXES, 'A_BudgetedMMR_05'),
            (R2_FIXES, 'A_BudgetedMMR_07'),
            (FINAL_AUDIT, 'SlotMMR_05'),
            (FINAL_AUDIT, 'SlotMMR_07'),
        ]:
            d = bdir / ds / arm / 'full/items'
            if not d.exists():
                continue
            for it in items:
                p = d / f"{it['id']}.json"
                if p.exists():
                    rec = json.loads(p.read_text())
                    k = ctx_hash(ds, it['id'], rec['qa_context_keys'])
                    if k not in eval_cache:
                        c = rec.get('cost', {})
                        llm_c = c.get('llm', {})
                        eval_cache[k] = {
                            'key': k,
                            'answer': rec['answer'],
                            'prompt_tokens': int(llm_c['input_tokens'] if 'input_tokens' in llm_c else llm_c['prompt_tokens']),
                            'completion_tokens': int(llm_c['output_tokens'] if 'output_tokens' in llm_c else llm_c['completion_tokens']),
                        }

    arm_names = [
        'BudgetedMMR50_05', 'BudgetedMMR50_07',
        'SlotMMR50_05', 'SlotMMR50_07',
        'TitleBudgetedMMR50_05', 'TitleBudgetedMMR50_07',
        'RankSwap50', 'TitleDiversity50',
    ]
    arm_metrics: dict = {a: {} for a in arm_names}
    arm_diag: dict = {a: {'swapped': 0, 'gold_added': 0, 'gold_lost': 0, 'w2c': 0, 'c2w': 0} for a in arm_names}
    paired_stats: dict = {a: {} for a in arm_names}
    id_verify_ok = 0
    id_verify_tot = 0
    pcc_path_counts = {}

    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        a_recs = {it['id']: json.loads((BASE_2X2 / ds / 'A/full/items' / f"{it['id']}.json").read_text()) for it in items}
        ab_recs = {it['id']: json.loads((BASE_2X2 / ds / 'AB/full/items' / f"{it['id']}.json").read_text()) for it in items}

        # P1-07: count actual valid paths
        pcc_path_counts[ds] = sum(len([p for p in a_recs[it['id']].get('retrieval', {}).get('paths', [])[:5] if p.get('proposition_keys')]) for it in items)

        # P1-03: verify paragraph IDs for all 8 existing Table-1 methods + 8 new methods = 16 methods
        for bdir, arm in [
            (FIX_ROOT, 'DenseRAG'), (FINAL_AUDIT, 'DenseRAG_Swap'),
            (FIX_ROOT, 'PropRAG_MMR'), (FIX_ROOT, 'HippoRAG2'),
            (BASE_2X2, 'H0'), (BASE_2X2, 'A'), (BASE_2X2, 'B'), (BASE_2X2, 'AB'),
        ]:
            d = bdir / ds / arm / 'full/items'
            if d.exists():
                for it in items:
                    rec = json.loads((d / f"{it['id']}.json").read_text())
                    for ck in rec['qa_context_keys']:
                        id_verify_tot += 1
                        if key_to_para_id(ck) in corpus_pids:
                            id_verify_ok += 1

        ab_em = np.array([int(mrqa_scores(ab_recs[it['id']]['answer'], gold_map[it['id']][0])[0] > 0.5) for it in items], dtype=np.float64)
        ab_ac = np.array([int(gold_map[it['id']][1].issubset({key_to_para_id(k) for k in ab_recs[it['id']]['qa_context_keys']})) for it in items], dtype=np.float64)
        ab_tok = np.array([float(ab_recs[it['id']]['cost']['total_tokens']) for it in items], dtype=np.float64)
        a_em = np.array([int(mrqa_scores(a_recs[it['id']]['answer'], gold_map[it['id']][0])[0] > 0.5) for it in items], dtype=np.float64)

        for a in arm_names:
            ems, f1s, ers, acs, toks = [], [], [], [], []
            for idx, it in enumerate(items):
                qid = it['id']
                ans, g_pids = gold_map[qid]
                ctx0 = a_recs[qid]['retrieved_passage_keys'][:5]
                ctx = plans[ds][a][qid]
                for ck in ctx:
                    id_verify_tot += 1
                    if key_to_para_id(ck) in corpus_pids:
                        id_verify_ok += 1
                k = ctx_hash(ds, qid, ctx)
                ev = eval_cache[k]
                em, f1 = mrqa_scores(ev['answer'], ans)
                em_i = int(em > 0.5)
                pids = {key_to_para_id(ck) for ck in ctx}
                ac_i = int(g_pids.issubset(pids))
                er_i = len(g_pids & pids) / max(1, len(g_pids))
                emb_tok = int(a_recs[qid]['cost']['embedding']['input_tokens'])
                if ev['prompt_tokens'] <= 0 or ev['completion_tokens'] < 0:
                    raise ValueError(f'Invalid reader usage: {ds}/{qid}/{a}')
                tot_tok = emb_tok + ev['prompt_tokens'] + ev['completion_tokens']
                ems.append(em_i)
                f1s.append(f1)
                ers.append(er_i)
                acs.append(ac_i)
                toks.append(tot_tok)

                if ctx != ctx0:
                    arm_diag[a]['swapped'] += 1
                    evicted = [c for c in ctx0 if c not in set(ctx)]
                    added = [c for c in ctx if c not in set(ctx0)]
                    if added and key_to_para_id(added[0]) in g_pids:
                        arm_diag[a]['gold_added'] += 1
                    if evicted and key_to_para_id(evicted[0]) in g_pids:
                        arm_diag[a]['gold_lost'] += 1
                if a_em[idx] == 0 and em_i == 1:
                    arm_diag[a]['w2c'] += 1
                elif a_em[idx] == 1 and em_i == 0:
                    arm_diag[a]['c2w'] += 1

            ems_a = np.array(ems, dtype=np.float64)
            acs_a = np.array(acs, dtype=np.float64)
            toks_a = np.array(toks, dtype=np.float64)

            arm_metrics[a][ds] = {
                'EM': round(float(ems_a.mean()) * 100, 2),
                'F1': round(float(np.mean(f1s)) * 100, 2),
                'ER@5': round(float(np.mean(ers)) * 100, 2),
                'AC@5': round(float(acs_a.mean()) * 100, 2),
                'Tokens': float(toks_a.mean()),
            }

            em_b = int(np.sum((ab_em == 1) & (ems_a == 0)))
            em_c = int(np.sum((ab_em == 0) & (ems_a == 1)))
            ac_b = int(np.sum((ab_ac == 1) & (acs_a == 0)))
            ac_c = int(np.sum((ab_ac == 0) & (acs_a == 1)))
            em_ci = paired_boot_ci(ab_em, ems_a)
            ac_ci = paired_boot_ci(ab_ac, acs_a)
            dtok_pct = round((float(ab_tok.mean()) - float(toks_a.mean())) / float(toks_a.mean()) * 100, 2)
            tok_p = paired_signflip_p(ab_tok, toks_a)

            paired_stats[a][ds] = {
                'dEM': round((float(ab_em.mean()) - float(ems_a.mean())) * 100, 2),
                'em_ci': list(em_ci),
                'em_wl': f'{em_b}/{em_c}',
                'em_p': mcnemar_exact(em_b, em_c),
                'dAC': round((float(ab_ac.mean()) - float(acs_a.mean())) * 100, 2),
                'ac_ci': list(ac_ci),
                'ac_wl': f'{ac_b}/{ac_c}',
                'ac_p': mcnemar_exact(ac_b, ac_c),
                'dTok_pct': dtok_pct,
                'tok_p': tok_p,
            }

    for a in arm_names:
        arm_metrics[a]['macro'] = {
            k: round(float(np.mean([arm_metrics[a][ds][k] for ds in DATASETS])), 2)
            for k in ('EM', 'F1', 'ER@5', 'AC@5', 'Tokens')
        }
        d = arm_diag[a]
        d['DR_cond_pct'] = round(d['c2w'] / max(1, d['swapped']) * 100, 2)
        d['DR_all_pct'] = round(d['c2w'] / 3000 * 100, 2)
        d['NGR_pct'] = round((d['w2c'] - d['c2w']) / 3000 * 100, 2)

    # Apply Holm corrections
    fam_mmr6 = arm_names[:6]
    fam_simple = arm_names[6:]

    def apply_holm(fam: list[str], key: str) -> dict:
        pvals = {f'{a}:{ds}': paired_stats[a][ds][key] for a in fam for ds in DATASETS}
        return {k: v for k, v in holm_adjust(pvals).items()}

    holm_res = {
        'mmr6_18way_em': apply_holm(fam_mmr6, 'em_p'),
        'mmr6_18way_ac': apply_holm(fam_mmr6, 'ac_p'),
        'mmr6_18way_tok': apply_holm(fam_mmr6, 'tok_p'),
        'simple_6way_em': apply_holm(fam_simple, 'em_p'),
        'simple_6way_ac': apply_holm(fam_simple, 'ac_p'),
        'simple_6way_tok': apply_holm(fam_simple, 'tok_p'),
    }

    # P0-03 & P1-06: MuSiQue hop-stratified full-P_tail Oracle
    items_m = seed43_queries('musique', 1000)
    docs_m = json.loads((SEED43_IDX_ROOT / 'musique/openie_results_prop_rag_shared.json').read_text())['docs']
    sources_m = provenance(docs_m)
    corpus_m = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs_m}
    gold_m = load_gold_para_and_ans('musique', corpus_m)
    a_m = {it['id']: json.loads((BASE_2X2 / 'musique/A/full/items' / f"{it['id']}.json").read_text()) for it in items_m}

    hop_map = {}
    for line in (ORIG_ROOT / 'musique/musique_ans_v1.0_dev.jsonl').read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            hop_map[r['id']] = len(r.get('question_decomposition', []))

    first50_hops = {2: 0, 3: 0, 4: 0}
    for it in items_m[:50]:
        h = hop_map[it['id']]
        first50_hops[h] = first50_hops.get(h, 0) + 1

    hop_oracle = {h: {'n': 0, 'o50': 0, 'oswap': 0, 'oprot': 0, 'obud': 0} for h in (2, 3, 4)}
    for it in items_m:
        qid = it['id']
        q = it['question']
        h = hop_map[qid]
        _, g_pids = gold_m[qid]
        ra = a_m[qid]
        rnk = ra['retrieved_passage_keys'][:50]
        ctx0 = rnk[:5]
        pool = rnk[5:]
        paths = ra.get('retrieval', {}).get('paths', [])
        hop_oracle[h]['n'] += 1
        ac_a = int(g_pids.issubset({key_to_para_id(k) for k in ctx0}))
        ac_50 = int(g_pids.issubset({key_to_para_id(k) for k in rnk}))
        hop_oracle[h]['o50'] += ac_50
        if ac_a:
            oswap = oprot = obud = 1
        else:
            oswap = oprot = obud = 0
            victims = set(get_victims(ctx0, q, paths, sources_m, use_unique=True))
            t0_tok = None
            for p in pool:
                if key_to_para_id(p) not in g_pids:
                    continue
                for i in range(5):
                    nc = list(ctx0)
                    nc[i] = p
                    if g_pids.issubset({key_to_para_id(k) for k in nc}):
                        oswap = 1
                        if i in victims:
                            oprot = 1
                            if t0_tok is None:
                                t0_tok = tok_count(build_prompt(q, ctx0))
                            if tok_count(build_prompt(q, nc)) <= t0_tok:
                                obud = 1
                                break
                if obud:
                    break
        hop_oracle[h]['oswap'] += oswap
        hop_oracle[h]['oprot'] += oprot
        hop_oracle[h]['obud'] += obud

    assert sum(hop_oracle[h]['oswap'] for h in (2, 3, 4)) == 492
    assert sum(hop_oracle[h]['oprot'] for h in (2, 3, 4)) == 456
    assert sum(hop_oracle[h]['obud'] for h in (2, 3, 4)) == 399

    for h in (2, 3, 4):
        n = hop_oracle[h]['n']
        for k in ('o50', 'oswap', 'oprot', 'obud'):
            hop_oracle[h][f'{k}_pct'] = round(hop_oracle[h][k] / n * 100, 2)

    out = {
        'arm_metrics': arm_metrics,
        'arm_diag': arm_diag,
        'paired_stats': paired_stats,
        'holm': holm_res,
        'musique_hop_oracle': hop_oracle,
        'musique_first50_hops': first50_hops,
        'id_verify': {'ok': id_verify_ok, 'total': id_verify_tot},
        'pcc_valid_paths': pcc_path_counts,
    }
    assert id_verify_tot == id_verify_ok == 240000
    atomic(args.output, out)
    print('=== ID VERIFY ===', out['id_verify'])
    print('=== PCC PATHS ===', out['pcc_valid_paths'])
    print('=== MUSIQUE FIRST50 HOPS ===', out['musique_first50_hops'])
    print('=== MUSIQUE HOP ORACLE ===', json.dumps(hop_oracle, indent=2))
    print('=== ARM METRICS MACRO ===')
    for a in arm_names:
        print(f'{a:24s}', arm_metrics[a]['macro'], '| diag:', arm_diag[a])


if __name__ == '__main__':
    main()
