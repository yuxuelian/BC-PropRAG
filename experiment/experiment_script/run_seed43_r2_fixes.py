#!/usr/bin/env python3
"""Run Round-2 P0-4 (A+Budgeted-MMR, lambda=0.5 & 0.7) and P1-4 (AB_FirstFeasible) on seed=43.

All arms share A's frozen Top-50 pool, K=5, same protected slots V, and same per-request
prompt token non-increase constraint tau(C') <= tau(C_0). Gold is never accessed at runtime.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import TOKENIZER, has_phrase, norm_t, title_of  # noqa: E402
from run_seed43_all_review_fixes import build_prompt, call_reader_exact, make_rpc  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, load_seed43_rag, seed43_queries  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
OUT_ROOT = ROOT / 'experiment/experiment_results/seed43-r2-fixes'


def get_replaceable_victims(ctx: list[str], question: str, paths: list[dict], sources: dict[str, set[str]]) -> list[int]:
    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    ctx_set = set(ctx)
    sole: set[str] = set()
    for path in paths[:5]:
        for pk in path.get('proposition_keys', []):
            carriers = ctx_set & sources.get(pk, set())
            if len(carriers) == 1:
                sole.update(carriers)
    victims = []
    for i in range(len(ctx) - 1, 2, -1):
        ck = ctx[i]
        t = ctx_titles[i]
        if ck in sole:
            continue
        if len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        victims.append(i)
    return victims


def get_all_anchor_candidates(ranking: list[str], question: str, budget: int = 5) -> list[str]:
    ctx = ranking[:budget]
    pool = ranking[budget:]
    q_norm = norm_t(question)
    ctx_title_set = {norm_t(title_of(c)) for c in ctx}
    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])
    cands = []
    seen = set()
    for p in pool:
        t = norm_t(title_of(p))
        if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t) and p not in seen:
            cands.append(p); seen.add(p)
    for p in pool[:20]:
        t = norm_t(title_of(p))
        if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t) and p not in seen:
            cands.append(p); seen.add(p)
    return cands


def run_dataset(dataset: str, workers: int = 10) -> None:
    items = seed43_queries(dataset, 1000)
    rag = load_seed43_rag(dataset)
    docs = json.loads((SEED43_IDX_ROOT / dataset / 'openie_results_prop_rag_shared.json').read_text())['docs']
    sources = provenance(docs)
    a_dir = BASE_2X2_ROOT / dataset / 'A/full/items'
    ab_dir = BASE_2X2_ROOT / dataset / 'AB/full/items'
    rpc = make_rpc()

    # Batch-encode all 1000 queries once for MMR similarity
    q_texts = [it['question'] for it in items]
    q_embs = np.asarray(rag.embedding_model.batch_encode(q_texts, norm=True), dtype=np.float32)
    q_emb_map = {it['id']: q_embs[idx] for idx, it in enumerate(items)}

    # Build fast chunk_key -> normalized embedding lookup
    all_keys = rag.chunk_embedding_store.get_all_ids()
    all_embs = np.asarray(rag.chunk_embedding_store.get_embeddings(all_keys), dtype=np.float32)
    all_embs = all_embs / np.maximum(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-12)
    emb_map = {k: all_embs[i] for i, k in enumerate(all_keys)}

    for arm in ('A_BudgetedMMR_05', 'A_BudgetedMMR_07', 'AB_FirstFeasible'):
        t0 = time.perf_counter()
        out_dir = OUT_ROOT / dataset / arm / 'full/items'
        out_dir.mkdir(parents=True, exist_ok=True)
        lam = 0.5 if arm == 'A_BudgetedMMR_05' else 0.7

        def work(q_obj):
            qid = q_obj['id']
            out_p = out_dir / f'{qid}.json'
            if out_p.exists():
                return
            a_rec = json.loads((a_dir / f'{qid}.json').read_text())
            ab_rec = json.loads((ab_dir / f'{qid}.json').read_text())
            rnk = a_rec['retrieved_passage_keys']
            paths = a_rec.get('retrieval', {}).get('paths', [])
            base_ctx = rnk[:5]
            victims = get_replaceable_victims(base_ctx, q_obj['question'], paths, sources)
            new_ctx = list(base_ctx)
            swapped = False

            if victims:
                if arm == 'AB_FirstFeasible':
                    cands = get_all_anchor_candidates(rnk, q_obj['question'], 5)
                else:
                    # Rank window W = rnk[5:25] by MMR score against base_ctx
                    qv = q_emb_map[qid]
                    ctx_vecs = np.stack([emb_map[c] for c in base_ctx if c in emb_map], axis=0)
                    win = [p for p in rnk[5:25] if p in emb_map]
                    scored = []
                    for p in win:
                        pv = emb_map[p]
                        rel = float(pv @ qv)
                        red = float(np.max(ctx_vecs @ pv))
                        scored.append((lam * rel - (1.0 - lam) * red, p))
                    scored.sort(key=lambda x: -x[0])
                    # Only test top-1 MMR candidate (same single-candidate budget as First-Candidate)
                    cands = [scored[0][1]] if scored else []

                if cands:
                    base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], base_ctx)})['count'])
                    for add in cands:
                        for v in victims:
                            cand_ctx = list(base_ctx)
                            cand_ctx[v] = add
                            cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], cand_ctx)})['count'])
                            if cand_tok <= base_tok:
                                new_ctx = cand_ctx
                                swapped = True
                                break
                        if swapped:
                            break

            if new_ctx == a_rec['qa_context_keys']:
                rec = dict(a_rec)
                rec['changed'] = False
                atomic(out_p, rec)
                return
            if new_ctx == ab_rec['qa_context_keys']:
                rec = dict(ab_rec)
                rec['changed'] = True
                atomic(out_p, rec)
                return
            answer, usage, t_llm = call_reader_exact(rpc, q_obj['question'], new_ctx)
            emb_c = a_rec['cost']['embedding']
            atomic(out_p, {
                'id': qid,
                'question': q_obj['question'],
                'answer': answer,
                'retrieved_passage_keys': rnk,
                'qa_context_keys': new_ctx,
                'changed': swapped,
                'status': 'success',
                'runtime_gold_access': 'none',
                'cost': {
                    'embedding': emb_c,
                    'llm': usage,
                    'total_tokens': int(emb_c['input_tokens']) + int(usage['total_tokens']),
                },
                'latency': {'end_to_end_seconds': a_rec['latency']['end_to_end_seconds'], 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, items))
        print(f'Completed {dataset}/{arm} in {time.perf_counter()-t0:.1f}s', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()
    for ds in args.datasets:
        run_dataset(ds, args.workers)


if __name__ == '__main__':
    main()
