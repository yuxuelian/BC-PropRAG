#!/usr/bin/env python3
"""Run supplemental P0/P1 experiments on seed=43 sealed indexes (K=5, workers=10, runtime_gold_access=none).

Arms:
- DenseRAG:     BGE-M3 dense top-5 retrieval + Qwen3.5-9B-AWQ-4bit reader
- PropRAG_MMR:  MMR (lambda=0.5, K=5) on frozen H0 Top-50 pool + reader
- A1:           Module A1 only (QueryEmbeddingReuse=True, second_stage_filter_k=40)
- A2:           Module A2 only (QueryEmbeddingReuse=False, second_stage_filter_k=0)
- B_no_q:       AB without question-entity anchor
- B_no_bridge:  AB without bridge-entity anchor
- B_no_rank:    AB without top-3 rank protection
- B_no_unique:  AB without sole-path-carrier protection
- B_no_tokguard:AB without per-request prompt token non-increase guard
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import TOKENIZER, has_phrase, norm_t, render_prompt, title_of  # noqa: E402
from replay_embedding_reuse_causal import (  # noqa: E402
    LLM_BASE,
    LLM_MODEL,
    READER_PROMPT,
    NoRedirect,
    verify_endpoints,
)
from query_embedding_reuse import QueryEmbeddingReuse  # noqa: E402
from run_seed43_experiment import (  # noqa: E402
    SEED43_IDX_ROOT,
    load_seed43_rag,
    seed43_queries,
    verify_seed43_index,
)
from runner_support import DATASETS, atomic, sha  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
SUPP_ROOT = ROOT / 'experiment/experiment_results/seed43-supplemental'


def make_rpc():
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url: str, payload: dict | None = None) -> dict:
        req = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode('utf8'), {'Content-Type': 'application/json'}
        )
        with opener.open(req, timeout=180) as r:
            return json.loads(r.read().decode('utf8'))

    return rpc


def call_reader(rpc, rag, question: str, ctx_keys: list[str]) -> tuple[str, dict, float]:
    passages = [rag.chunk_embedding_store.get_row(k)['content'] for k in ctx_keys]
    prompt = render_prompt(question, passages)
    t0 = time.perf_counter()
    ans_res = rpc(
        f'{LLM_BASE}/chat/completions',
        {
            'model': LLM_MODEL,
            'messages': [
                {'role': 'user', 'content': prompt},
            ],
            'temperature': 0.0,
            'max_tokens': 4000,
            'chat_template_kwargs': {'enable_thinking': False},
        },
    )
    dt = time.perf_counter() - t0
    raw = ans_res['choices'][0]['message']['content'].strip()
    answer = raw.split('Answer:', 1)[-1].strip() if 'Answer:' in raw else raw
    usage = ans_res.get('usage', {})
    return answer, usage, dt


def propose_ablated_swap(
    ranking: list[str],
    question: str,
    paths: list[dict],
    sources: dict[str, set[str]],
    budget: int,
    *,
    use_q: bool = True,
    use_bridge: bool = True,
    protect_rank: bool = True,
    protect_unique: bool = True,
) -> tuple[str | None, list[int], str]:
    ctx = ranking[:budget]
    pool = ranking[budget:]
    if not pool:
        return None, [], 'no_pool'

    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    ctx_title_set = set(ctx_titles)
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])

    addition = None
    reason = 'none'
    if use_q:
        for p in pool:
            t = norm_t(title_of(p))
            if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
                addition = p
                reason = 'uncovered_question_title'
                break
    if addition is None and use_bridge:
        for p in pool[:20]:
            t = norm_t(title_of(p))
            if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                addition = p
                reason = 'uncovered_top2_bridge_title'
                break
    if addition is None:
        return None, [], 'no_uncovered_addition'

    ctx_set = set(ctx)
    sole_path_carriers: set[str] = set()
    if protect_unique:
        for path in paths[:5]:
            for pk in path.get('proposition_keys', []):
                carriers = ctx_set & sources.get(pk, set())
                if len(carriers) == 1:
                    sole_path_carriers.update(carriers)

    min_idx = 2 if protect_rank else -1
    victims = []
    for i in range(budget - 1, min_idx, -1):
        ck = ctx[i]
        t = ctx_titles[i]
        if protect_unique and ck in sole_path_carriers:
            continue
        if protect_unique and len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        victims.append(i)

    if not victims:
        return addition, [], f'{reason}_no_replaceable_victim'
    return addition, victims, reason


def mmr_select(q_vec: np.ndarray, cand_keys: list[str], emb_mat: np.ndarray, k: int = 5, lam: float = 0.5) -> list[str]:
    if len(cand_keys) <= k:
        return cand_keys
    q_sims = emb_mat @ q_vec
    selected = [0]
    remaining = list(range(1, len(cand_keys)))
    while len(selected) < k and remaining:
        best_idx = None
        best_score = -1e9
        sel_mat = emb_mat[selected]
        for idx in remaining:
            rel = float(q_sims[idx])
            red = float(np.max(sel_mat @ emb_mat[idx]))
            score = lam * rel - (1.0 - lam) * red
            if score > best_score:
                best_score = score
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
    return [cand_keys[i] for i in selected]


def run_arm(dataset: str, arm: str, items: list[dict], rag, sources: dict, out_dir: Path, workers: int) -> None:
    items_dir = out_dir / 'items'
    items_dir.mkdir(parents=True, exist_ok=True)
    rpc = make_rpc()

    if arm in ('A1', 'A2'):
        filter_k = 40 if arm == 'A1' else 0
        reuse = (arm == 'A1')
        rag.global_config.second_stage_filter_k = filter_k
        emb_model = rag.embedding_model
        orig_create = emb_model.client.embeddings.create
        from contextvars import ContextVar
        meter_var: ContextVar[list | None] = ContextVar('meter', default=None)

        def metered_create(*c_args, **c_kwargs):
            t0 = time.perf_counter()
            resp = orig_create(*c_args, **c_kwargs)
            dt = time.perf_counter() - t0
            m = meter_var.get()
            if m is not None:
                m.append({'tokens': int(resp.usage.prompt_tokens), 'seconds': dt})
            return resp

        emb_model.client.embeddings.create = metered_create
        if reuse:
            emb_model.batch_encode = QueryEmbeddingReuse(emb_model.batch_encode)

        def work_a(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            m = []
            tok = meter_var.set(m)
            t0 = time.perf_counter()
            scope_tok = emb_model.batch_encode.scope.set((q_obj['question'], {})) if reuse else None
            try:
                res = rag.retrieve([q_obj['question']], num_to_retrieve=50)[0]
            finally:
                if scope_tok is not None:
                    emb_model.batch_encode.scope.reset(scope_tok)
                meter_var.reset(tok)
            t_ret = time.perf_counter() - t0
            from src.proprag.utils.misc_utils import compute_mdhash_id
            rnk = [compute_mdhash_id(d, 'chunk-') for d in res.docs]
            ctx = rnk[:5]
            answer, usage, t_llm = call_reader(rpc, rag, q_obj['question'], ctx)
            e2e = time.perf_counter() - t0
            emb_calls = len(m)
            emb_tok = sum(x['tokens'] for x in m)
            emb_sec = sum(x['seconds'] for x in m)
            atomic(out_p, {
                'id': qid,
                'question': q_obj['question'],
                'answer': answer,
                'retrieved_passage_keys': rnk,
                'qa_context_keys': ctx,
                'changed': False,
                'status': 'success',
                'runtime_gold_access': 'none',
                'cost': {
                    'embedding': {'calls': emb_calls, 'input_tokens': emb_tok},
                    'llm': {'total_tokens': int(usage.get('total_tokens', 0)), 'prompt_tokens': int(usage.get('prompt_tokens', 0)), 'completion_tokens': int(usage.get('completion_tokens', 0))},
                    'total_tokens': emb_tok + int(usage.get('total_tokens', 0)),
                },
                'latency': {'end_to_end_seconds': e2e, 'retrieval_seconds': t_ret, 'embedding_seconds': emb_sec, 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_a, items))
        return

    if arm == 'DenseRAG':
        # Preload normalized chunk embeddings matrix
        chunk_keys = rag.chunk_embedding_store.get_all_ids()
        chunk_embs = np.asarray(rag.chunk_embedding_store.get_embeddings(chunk_keys), dtype=np.float32)
        norms = np.linalg.norm(chunk_embs, axis=1, keepdims=True)
        chunk_embs = chunk_embs / np.maximum(norms, 1e-12)

        def work_dense(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            t0 = time.perf_counter()
            q_emb = np.asarray(rag.embedding_model.batch_encode([q_obj['question']], norm=True)[0], dtype=np.float32)
            t_emb = time.perf_counter() - t0
            sims = chunk_embs @ q_emb
            top_idx = np.argpartition(-sims, 50)[:50]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            rnk = [chunk_keys[i] for i in top_idx]
            ctx = rnk[:5]
            answer, usage, t_llm = call_reader(rpc, rag, q_obj['question'], ctx)
            e2e = time.perf_counter() - t0
            emb_tok = int(rag.embedding_model.tokenizer.encode(q_obj['question']).__len__()) if hasattr(rag.embedding_model, 'tokenizer') else len(q_obj['question'].split())
            atomic(out_p, {
                'id': qid,
                'question': q_obj['question'],
                'answer': answer,
                'retrieved_passage_keys': rnk,
                'qa_context_keys': ctx,
                'changed': False,
                'status': 'success',
                'runtime_gold_access': 'none',
                'cost': {
                    'embedding': {'calls': 1, 'input_tokens': emb_tok},
                    'llm': {'total_tokens': int(usage.get('total_tokens', 0)), 'prompt_tokens': int(usage.get('prompt_tokens', 0)), 'completion_tokens': int(usage.get('completion_tokens', 0))},
                    'total_tokens': emb_tok + int(usage.get('total_tokens', 0)),
                },
                'latency': {'end_to_end_seconds': e2e, 'embedding_seconds': t_emb, 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_dense, items))
        return

    if arm == 'PropRAG_MMR':
        h0_dir = BASE_2X2_ROOT / dataset / 'H0/full/items'

        def work_mmr(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            h0_rec = json.loads((h0_dir / f'{qid}.json').read_text())
            rnk = h0_rec['retrieved_passage_keys'][:50]
            q_emb = np.asarray(rag.embedding_model.batch_encode([q_obj['question']], norm=True)[0], dtype=np.float32)
            cand_embs = np.asarray(rag.chunk_embedding_store.get_embeddings(rnk), dtype=np.float32)
            cand_embs = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=1, keepdims=True), 1e-12)
            ctx = mmr_select(q_emb, rnk, cand_embs, k=5, lam=0.5)
            changed = (ctx != h0_rec['qa_context_keys'])
            if not changed:
                rec = dict(h0_rec)
                rec['changed'] = False
                atomic(out_p, rec)
                return
            answer, usage, t_llm = call_reader(rpc, rag, q_obj['question'], ctx)
            emb_c = h0_rec['cost']['embedding']
            tot_t = int(emb_c['input_tokens']) + int(usage.get('total_tokens', 0))
            atomic(out_p, {
                'id': qid,
                'question': q_obj['question'],
                'answer': answer,
                'retrieved_passage_keys': rnk,
                'qa_context_keys': ctx,
                'changed': True,
                'status': 'success',
                'runtime_gold_access': 'none',
                'cost': {
                    'embedding': emb_c,
                    'llm': {'total_tokens': int(usage.get('total_tokens', 0)), 'prompt_tokens': int(usage.get('prompt_tokens', 0)), 'completion_tokens': int(usage.get('completion_tokens', 0))},
                    'total_tokens': tot_t,
                },
                'latency': {'end_to_end_seconds': h0_rec['latency']['end_to_end_seconds']},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_mmr, items))
        return

    # Module B internal ablations on top of A's frozen Top-50 pool
    a_dir = BASE_2X2_ROOT / dataset / 'A/full/items'
    ab_dir = BASE_2X2_ROOT / dataset / 'AB/full/items'
    flags = {
        'B_no_q': dict(use_q=False, use_bridge=True, protect_rank=True, protect_unique=True, tok_guard=True),
        'B_no_bridge': dict(use_q=True, use_bridge=False, protect_rank=True, protect_unique=True, tok_guard=True),
        'B_no_rank': dict(use_q=True, use_bridge=True, protect_rank=False, protect_unique=True, tok_guard=True),
        'B_no_unique': dict(use_q=True, use_bridge=True, protect_rank=True, protect_unique=False, tok_guard=True),
        'B_no_tokguard': dict(use_q=True, use_bridge=True, protect_rank=True, protect_unique=True, tok_guard=False),
    }[arm]

    def work_b_ablate(q_obj):
        qid = q_obj['id']
        out_p = items_dir / f'{qid}.json'
        if out_p.exists():
            return
        a_rec = json.loads((a_dir / f'{qid}.json').read_text())
        ab_rec = json.loads((ab_dir / f'{qid}.json').read_text())
        rnk = a_rec['retrieved_passage_keys']
        paths = a_rec.get('selected_paths', [])
        base_ctx = rnk[:5]
        add, victims, reason = propose_ablated_swap(
            rnk, q_obj['question'], paths, sources, 5,
            use_q=flags['use_q'], use_bridge=flags['use_bridge'],
            protect_rank=flags['protect_rank'], protect_unique=flags['protect_unique'],
        )
        new_ctx = list(base_ctx)
        swapped = False
        if add is not None and victims:
            if not flags['tok_guard']:
                new_ctx[victims[0]] = add
                swapped = True
            else:
                base_passages = [rag.chunk_embedding_store.get_row(k)['content'] for k in base_ctx]
                base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': render_prompt(q_obj['question'], base_passages)})['count'])
                for v in victims:
                    cand_ctx = list(base_ctx)
                    cand_ctx[v] = add
                    cand_passages = [rag.chunk_embedding_store.get_row(k)['content'] for k in cand_ctx]
                    cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': render_prompt(q_obj['question'], cand_passages)})['count'])
                    if cand_tok <= base_tok:
                        new_ctx = cand_ctx
                        swapped = True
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
        answer, usage, t_llm = call_reader(rpc, rag, q_obj['question'], new_ctx)
        emb_c = a_rec['cost']['embedding']
        tot_t = int(emb_c['input_tokens']) + int(usage.get('total_tokens', 0))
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
                'llm': {'total_tokens': int(usage.get('total_tokens', 0)), 'prompt_tokens': int(usage.get('prompt_tokens', 0)), 'completion_tokens': int(usage.get('completion_tokens', 0))},
                'total_tokens': tot_t,
            },
            'latency': {'end_to_end_seconds': a_rec['latency']['end_to_end_seconds']},
        })

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work_b_ablate, items))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=DATASETS, required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()

    verify_endpoints(build_opener(ProxyHandler({}), NoRedirect()))
    root, _, _ = verify_seed43_index(args.dataset)
    items = seed43_queries(args.dataset, args.limit)
    rag = load_seed43_rag(args.dataset)
    docs = json.loads((root / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs']
    sources = provenance(docs)

    for arm in args.arms:
        out_dir = SUPP_ROOT / args.dataset / arm / ('full' if args.limit == 1000 else f'smoke-{args.limit}')
        run_arm(args.dataset, arm, items, rag, sources, out_dir, args.workers)
        print(f'Completed {args.dataset}/{arm} ({args.limit})', flush=True)


if __name__ == '__main__':
    main()
