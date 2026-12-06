#!/usr/bin/env python3
"""Measure remaining P2-12 and P1-02 timing details:
1. P2-12: Default Module B selection latency vs AB_FirstFeasible (ms, across all 3000 questions)
2. P1-02: Single-concurrency (workers=1) 3-run stability & sub-stage breakdown (dense, beam+re-encode, PPR)
   on MuSiQue (n=50) for H0 vs A.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import has_phrase, norm_t, title_of  # noqa: E402
from replay_embedding_reuse_causal import NoRedirect  # noqa: E402
from run_seed43_all_review_fixes import build_prompt  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, load_seed43_rag, seed43_queries  # noqa: E402
from run_seed43_final_audit import get_victims  # noqa: E402
from run_seed43_r2_fixes import get_all_anchor_candidates  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

RES_ROOT = ROOT / 'experiment/experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2/3128f9d-20261204'
OUT_DIR = RES_ROOT / 'seed43-20261206-audit'
TOK_PATH = '/home/kaibo/old-2t/model-service/models/Qwen3.5-9B-AWQ-4bit'
tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)


def tok_count(prompt: str) -> int:
    return len(tok.encode(prompt, add_special_tokens=True))


def measure_p2_12() -> dict:
    out = {}
    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        a_recs = {it['id']: json.loads((BASE_2X2 / ds / 'A/full/items' / f"{it['id']}.json").read_text()) for it in items}

        t_def, t_ff = [], []
        tok_calls_def, tok_calls_ff = [], []
        for it in items:
            qid = it['id']
            q = it['question']
            ra = a_recs[qid]
            rnk = ra['retrieved_passage_keys'][:50]
            ctx0 = rnk[:5]
            paths = ra.get('retrieval', {}).get('paths', [])

            # Default single-candidate strategy
            t0 = time.perf_counter()
            cands_all = get_all_anchor_candidates(rnk, q, 5)
            victims = get_victims(ctx0, q, paths, sources, use_unique=True)
            nc = 0
            if cands_all and victims:
                base_t = tok_count(build_prompt(q, ctx0))
                nc += 1
                p_plus = cands_all[0]
                for i in victims:
                    new_ctx = list(ctx0)
                    new_ctx[i] = p_plus
                    nc += 1
                    if tok_count(build_prompt(q, new_ctx)) <= base_t:
                        break
            t_def.append((time.perf_counter() - t0) * 1000.0)
            tok_calls_def.append(nc)

            # First-feasible strategy
            t0 = time.perf_counter()
            cands_all = get_all_anchor_candidates(rnk, q, 5)
            victims = get_victims(ctx0, q, paths, sources, use_unique=True)
            nc2 = 0
            if cands_all and victims:
                base_t = tok_count(build_prompt(q, ctx0))
                nc2 += 1
                found = False
                for p_plus in cands_all:
                    for i in victims:
                        new_ctx = list(ctx0)
                        new_ctx[i] = p_plus
                        nc2 += 1
                        if tok_count(build_prompt(q, new_ctx)) <= base_t:
                            found = True
                            break
                    if found:
                        break
            t_ff.append((time.perf_counter() - t0) * 1000.0)
            tok_calls_ff.append(nc2)

        out[ds] = {
            'default_mean_ms': round(float(np.mean(t_def)), 3),
            'default_p95_ms': round(float(np.percentile(t_def, 95)), 3),
            'default_avg_tok_calls': round(float(np.mean(tok_calls_def)), 3),
            'first_feasible_mean_ms': round(float(np.mean(t_ff)), 3),
            'first_feasible_p95_ms': round(float(np.percentile(t_ff, 95)), 3),
            'first_feasible_avg_tok_calls': round(float(np.mean(tok_calls_ff)), 3),
        }
    return out


def wait_bge() -> None:
    opener = build_opener(ProxyHandler({}), NoRedirect())
    for _ in range(60):
        try:
            with opener.open(Request('http://127.0.0.1:12001/v1/models'), timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError('bge-m3 not ready on port 12001')


def measure_p1_02_musique() -> dict:
    wait_bge()
    items = seed43_queries('musique', 50)
    rag = load_seed43_rag('musique')

    # Wrap dense_passage_retrieval, find_paths, and run_ppr to time sub-stages
    from query_embedding_reuse import QueryEmbeddingReuse

    def run_pass(mode: str) -> dict:
        if mode == 'H0':
            rag.global_config.second_stage_filter_k = 40
        else:
            rag.global_config.second_stage_filter_k = 0

        t_total, t_dense, t_ppr, t_emb = [], [], [], []
        orig_dense = rag.dense_passage_retrieval
        orig_ppr = rag.run_ppr
        orig_enc = rag.embedding_model.batch_encode

        for it in items:
            q = it['question']
            acc = {'dense': 0.0, 'ppr': 0.0, 'emb': 0.0}

            def w_dense(*a, **kw):
                s = time.perf_counter()
                r = orig_dense(*a, **kw)
                acc['dense'] += time.perf_counter() - s
                return r

            def w_ppr(*a, **kw):
                s = time.perf_counter()
                r = orig_ppr(*a, **kw)
                acc['ppr'] += time.perf_counter() - s
                return r

            def w_enc(*a, **kw):
                s = time.perf_counter()
                r = orig_enc(*a, **kw)
                acc['emb'] += time.perf_counter() - s
                return r

            reuse = QueryEmbeddingReuse(w_enc)
            rag.dense_passage_retrieval = w_dense
            rag.run_ppr = w_ppr
            rag.embedding_model.batch_encode = reuse
            try:
                s0 = time.perf_counter()
                with reuse.query(q, enabled=(mode == 'A')):
                    rag.graph_search_with_proposition_entities(q, {})
                t_total.append(time.perf_counter() - s0)
                t_dense.append(acc['dense'])
                t_ppr.append(acc['ppr'])
                t_emb.append(acc['emb'])
            finally:
                rag.dense_passage_retrieval = orig_dense
                rag.run_ppr = orig_ppr
                rag.embedding_model.batch_encode = orig_enc

        tot_m = float(np.mean(t_total))
        den_m = float(np.mean(t_dense))
        ppr_m = float(np.mean(t_ppr))
        emb_m = float(np.mean(t_emb))
        return {
            'total_s': round(tot_m, 4),
            'dense_s': round(den_m, 4),
            'beam_and_reenc_s': round(max(0.0, tot_m - den_m - ppr_m), 4),
            'ppr_s': round(ppr_m, 4),
            'embed_rpc_s': round(emb_m, 4),
        }

    # 3 repeated runs for single-concurrency stability
    h0_runs = [run_pass('H0') for _ in range(3)]
    a_runs = [run_pass('A') for _ in range(3)]
    h0_tot = [r['total_s'] for r in h0_runs]
    a_tot = [r['total_s'] for r in a_runs]
    drop_pcts = [(h - a) / h * 100.0 for h, a in zip(h0_tot, a_tot)]
    return {
        'n_queries': 50,
        'workers': 1,
        'H0_runs': h0_runs,
        'A_runs': a_runs,
        'H0_total_mean_std_s': [round(float(np.mean(h0_tot)), 4), round(float(np.std(h0_tot, ddof=1)), 4)],
        'A_total_mean_std_s': [round(float(np.mean(a_tot)), 4), round(float(np.std(a_tot, ddof=1)), 4)],
        'retrieval_drop_mean_std_pct': [round(float(np.mean(drop_pcts)), 2), round(float(np.std(drop_pcts, ddof=1)), 2)],
    }


def main() -> None:
    res = {
        'p2_12_selection_timing': measure_p2_12(),
        'p1_02_musique_single_concurrency': measure_p1_02_musique(),
    }
    atomic(OUT_DIR / 'p1_p2_timing_audit.json', res)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
