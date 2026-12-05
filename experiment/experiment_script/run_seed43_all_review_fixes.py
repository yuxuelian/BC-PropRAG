#!/usr/bin/env python3
"""Run all P0/P1/P2 review-fix experiments on seed=43 with the EXACT READER_PROMPT of H0/A/B/AB.

Output root: experiment/experiment_results/seed43-review-fixes/{dataset}/{arm}/full/items/{qid}.json
Gold is never accessed at runtime (runtime_gold_access='none').
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import TOKENIZER, has_phrase, norm_t, title_of  # noqa: E402
from replay_embedding_reuse_causal import (  # noqa: E402
    LLM_BASE,
    LLM_MODEL,
    READER_PROMPT,
    NoRedirect,
)
from run_seed43_experiment import SEED43_IDX_ROOT, seed43_queries  # noqa: E402
from run_seed43_supplemental import propose_ablated_swap  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
SUPP_OLD_ROOT = ROOT / 'experiment/experiment_results/seed43-supplemental'
HIPPO_RUN_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/runs/20261202-612eca3-seed43'
HIPPO_ARC_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/shared/archive-seed43-v1'
OUT_ROOT = ROOT / 'experiment/experiment_results/seed43-review-fixes'


def make_rpc():
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url: str, payload: dict | None = None) -> dict:
        req = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode('utf8'), {'Content-Type': 'application/json'}
        )
        for attempt in range(3):
            try:
                with opener.open(req, timeout=180) as r:
                    return json.loads(r.read().decode('utf8'))
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError('unreachable')

    return rpc


def build_prompt(question: str, ctx_keys: list[str]) -> str:
    return READER_PROMPT.substitute(
        passages=''.join(f'Wikipedia Title: {kk.removeprefix("chunk-")}\n\n' for kk in ctx_keys),
        question=question,
    )


def call_reader_exact(rpc, question: str, ctx_keys: list[str]) -> tuple[str, dict, float]:
    prompt = build_prompt(question, ctx_keys)
    t0 = time.perf_counter()
    reply = rpc(
        f'{LLM_BASE}/chat/completions',
        {
            'model': LLM_MODEL,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0,
            'max_tokens': 4000,
            'enable_thinking': False,
            'chat_template_kwargs': {'enable_thinking': False},
        },
    )
    dt = time.perf_counter() - t0
    text = reply['choices'][0]['message'].get('content') or ''
    if '<think>' in text and '</think>' in text:
        text = text.split('</think>', 1)[-1].strip()
    answer = text.split('Answer:', 1)[-1].strip() if 'Answer:' in text else text.strip()
    u = reply['usage']
    return answer, {
        'prompt_tokens': int(u['prompt_tokens']),
        'completion_tokens': int(u['completion_tokens']),
        'total_tokens': int(u['total_tokens']),
    }, dt


def load_hippo_chunk_map(dataset: str) -> dict[str, str]:
    pq_path = HIPPO_ARC_ROOT / dataset / 'Qwen3.5-9B-AWQ-4bit_bge-m3/chunk_embeddings/vdb_chunk.parquet'
    tbl = pq.read_table(pq_path, columns=['hash_id', 'content'])
    return {h: 'chunk-' + c for h, c in zip(tbl['hash_id'].to_pylist(), tbl['content'].to_pylist())}


def run_arm(dataset: str, arm: str, items: list[dict], sources: dict, hippo_map: dict | None, workers: int) -> None:
    out_dir = OUT_ROOT / dataset / arm / ('full' if len(items) == 1000 else f'smoke-{len(items)}')
    items_dir = out_dir / 'items'
    items_dir.mkdir(parents=True, exist_ok=True)
    rpc = make_rpc()

    if arm in ('DenseRAG', 'PropRAG_MMR'):
        old_dir = SUPP_OLD_ROOT / dataset / arm / 'full/items'
        h0_dir = BASE_2X2_ROOT / dataset / 'H0/full/items'

        def work_ext(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            old_rec = json.loads((old_dir / f'{qid}.json').read_text())
            ctx = old_rec['qa_context_keys']
            if arm == 'PropRAG_MMR':
                h0_rec = json.loads((h0_dir / f'{qid}.json').read_text())
                if ctx == h0_rec['qa_context_keys']:
                    rec = dict(h0_rec)
                    rec['changed'] = False
                    atomic(out_p, rec)
                    return
            answer, usage, t_llm = call_reader_exact(rpc, q_obj['question'], ctx)
            emb_c = old_rec['cost']['embedding']
            ret_sec = old_rec['latency'].get('embedding_seconds', 0.0) if arm == 'DenseRAG' else (
                old_rec['latency'].get('end_to_end_seconds', 0.0) - t_llm
            )
            e2e = (old_rec['latency'].get('embedding_seconds', 0.0) + t_llm) if arm == 'DenseRAG' else old_rec['latency']['end_to_end_seconds']
            atomic(out_p, {
                'id': qid,
                'question': q_obj['question'],
                'answer': answer,
                'retrieved_passage_keys': old_rec['retrieved_passage_keys'],
                'qa_context_keys': ctx,
                'changed': old_rec.get('changed', False),
                'status': 'success',
                'runtime_gold_access': 'none',
                'cost': {
                    'embedding': emb_c,
                    'llm': usage,
                    'total_tokens': int(emb_c['input_tokens']) + int(usage['total_tokens']),
                },
                'latency': {'end_to_end_seconds': max(e2e, t_llm), 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_ext, items))
        return

    if arm == 'HippoRAG2':
        assert hippo_map is not None
        hippo_dir = HIPPO_RUN_ROOT / f'{dataset}-top17_cap-full/items'
        hippo_by_id = {}
        for p in hippo_dir.glob('*.json'):
            rec_h = json.loads(p.read_text())
            hippo_by_id[rec_h['id']] = rec_h

        def work_hippo(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            h_rec = hippo_by_id[qid]
            rnk = [hippo_map[cid] for cid in h_rec['initial_documents'] if cid in hippo_map]
            ctx = rnk[:5]
            answer, usage, t_llm = call_reader_exact(rpc, q_obj['question'], ctx)
            # Include HippoRAG2's native_fact_filter LLM tokens + embedding tokens
            emb_toks = sum(int(x) for x in h_rec['cost'].get('embedding_prompt_tokens', []))
            emb_calls = len(h_rec['cost'].get('embedding_prompt_tokens', []))
            filter_in = sum(int(x.get('input', 0)) for x in h_rec['cost'].get('llm', []) if x.get('task') == 'native_fact_filter')
            filter_out = sum(int(x.get('output', 0)) for x in h_rec['cost'].get('llm', []) if x.get('task') == 'native_fact_filter')
            filter_lat = sum(float(x.get('latency', 0.0)) for x in h_rec['cost'].get('llm', []) if x.get('task') == 'native_fact_filter')
            tot_llm = filter_in + filter_out + usage['total_tokens']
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
                    'embedding': {'calls': emb_calls, 'input_tokens': emb_toks},
                    'llm': {
                        'prompt_tokens': filter_in + usage['prompt_tokens'],
                        'completion_tokens': filter_out + usage['completion_tokens'],
                        'total_tokens': tot_llm,
                        'filter_tokens': filter_in + filter_out,
                        'reader_tokens': usage['total_tokens'],
                    },
                    'total_tokens': emb_toks + tot_llm,
                },
                'latency': {'end_to_end_seconds': filter_lat + t_llm, 'filter_seconds': filter_lat, 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_hippo, items))
        return

    if arm in ('B_no_q', 'B_no_bridge', 'B_no_rank', 'B_no_unique', 'B_no_tokguard'):
        a_dir = BASE_2X2_ROOT / dataset / 'A/full/items'
        ab_dir = BASE_2X2_ROOT / dataset / 'AB/full/items'
        flags = {
            'B_no_q': dict(use_q=False, use_bridge=True, protect_rank=True, protect_unique=True, tok_guard=True),
            'B_no_bridge': dict(use_q=True, use_bridge=False, protect_rank=True, protect_unique=True, tok_guard=True),
            'B_no_rank': dict(use_q=True, use_bridge=True, protect_rank=False, protect_unique=True, tok_guard=True),
            'B_no_unique': dict(use_q=True, use_bridge=True, protect_rank=True, protect_unique=False, tok_guard=True),
            'B_no_tokguard': dict(use_q=True, use_bridge=True, protect_rank=True, protect_unique=True, tok_guard=False),
        }[arm]

        def work_b(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            a_rec = json.loads((a_dir / f'{qid}.json').read_text())
            ab_rec = json.loads((ab_dir / f'{qid}.json').read_text())
            rnk = a_rec['retrieved_passage_keys']
            paths = a_rec.get('retrieval', {}).get('paths', [])
            base_ctx = rnk[:5]
            add, victims, _ = propose_ablated_swap(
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
                    base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], base_ctx)})['count'])
                    for v in victims:
                        cand_ctx = list(base_ctx)
                        cand_ctx[v] = add
                        cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], cand_ctx)})['count'])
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
            list(ex.map(work_b, items))
        return

    if arm in ('H0_k4', 'AB_k4', 'H0_k10', 'AB_k10'):
        k_val = 4 if arm.endswith('k4') else 10
        is_ab = arm.startswith('AB')
        src_dir = BASE_2X2_ROOT / dataset / ('A' if is_ab else 'H0') / 'full/items'

        def work_k(q_obj):
            qid = q_obj['id']
            out_p = items_dir / f'{qid}.json'
            if out_p.exists():
                return
            src_rec = json.loads((src_dir / f'{qid}.json').read_text())
            rnk = src_rec['retrieved_passage_keys']
            base_ctx = rnk[:k_val]
            new_ctx = list(base_ctx)
            swapped = False
            if is_ab:
                paths = src_rec.get('retrieval', {}).get('paths', [])
                add, victims, _ = propose_ablated_swap(
                    rnk, q_obj['question'], paths, sources, k_val,
                    use_q=True, use_bridge=True, protect_rank=True, protect_unique=True,
                )
                if add is not None and victims:
                    base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], base_ctx)})['count'])
                    for v in victims:
                        cand_ctx = list(base_ctx)
                        cand_ctx[v] = add
                        cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(q_obj['question'], cand_ctx)})['count'])
                        if cand_tok <= base_tok:
                            new_ctx = cand_ctx
                            swapped = True
                            break
            answer, usage, t_llm = call_reader_exact(rpc, q_obj['question'], new_ctx)
            emb_c = src_rec['cost']['embedding']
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
                'latency': {'end_to_end_seconds': src_rec['latency'].get('retrieval_seconds', 0.0) + t_llm, 'llm_seconds': t_llm},
            })

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work_k, items))
        return

    raise ValueError(f'unknown arm: {arm}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=DATASETS, required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()

    items = seed43_queries(args.dataset, args.limit)
    docs = json.loads((SEED43_IDX_ROOT / args.dataset / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs']
    sources = provenance(docs)
    hippo_map = load_hippo_chunk_map(args.dataset) if 'HippoRAG2' in args.arms else None

    for arm in args.arms:
        t0 = time.perf_counter()
        run_arm(args.dataset, arm, items, sources, hippo_map, args.workers)
        print(f'Completed {args.dataset}/{arm} ({args.limit}) in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
