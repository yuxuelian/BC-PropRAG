#!/usr/bin/env python3
"""Run seed=43 2x2 factorial PropRAG experiments (H0, A, B, A+B) on sealed 02_indexs_seed43.

Arms:
- H0:   Baseline PropRAG (second_stage_filter_k=40, query_embedding_reuse=False, swap=False)
- A:    Module A only (second_stage_filter_k=0, query_embedding_reuse=True, swap=False)
- B:    Module B only (C11 uniqueness-guarded swap on top of frozen H0 Top-50 pool)
- AB:   Module A + Module B (C11 uniqueness-guarded swap on top of frozen A Top-50 pool)

Budget K=5 (standard Top-5 reader cutoff), Qwen3.5-9B-AWQ-4bit (temp=0, thinking=False),
bge-m3 embedding, --workers=10, one shared read-only sealed index per dataset process.
Gold is never read at runtime.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from query_embedding_reuse import QueryEmbeddingReuse  # noqa: E402
from replay_c10 import TOKENIZER, render_prompt  # noqa: E402
from replay_c11 import propose_c11_swaps  # noqa: E402
from replay_embedding_reuse_causal import (  # noqa: E402
    EMB_BASE,
    EMB_MODEL,
    LLM_BASE,
    LLM_MODEL,
    READER_PROMPT,
    NoRedirect,
    verify_endpoints,
)
from runner_support import DATASETS, atomic, rows, sha  # noqa: E402

SEED43_Q_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/shared/sample-audit-v1'
SEED43_IDX_ROOT = ROOT / 'experiment/shared/02_indexs_seed43'
RESULTS_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2'


def seed43_queries(dataset: str, limit: int) -> list[dict]:
    qfile = SEED43_Q_ROOT / dataset / 'seed43-archive.queries.jsonl'
    items = [{'id': r['id'], 'question': r['question']} for r in rows(qfile)[:limit]]
    if len(items) != limit or len({x['id'] for x in items}) != limit:
        raise ValueError(f'invalid seed43 query slice for {dataset}: {len(items)}')
    return items


def verify_seed43_index(dataset: str) -> tuple[Path, Path, dict]:
    root = SEED43_IDX_ROOT / dataset
    seal = json.loads((root / 'SEALED.json').read_text(encoding='utf8'))
    if not seal.get('sealed') or seal.get('dataset') != dataset or seal.get('split') != 'seed43':
        raise ValueError(f'invalid seed43 seal for {dataset}')
    work = root / seal['index_root']
    for rel, digest in seal['files'].items():
        p = root / rel
        if not p.is_file() or p.is_symlink() or sha(p) != digest:
            raise ValueError(f'corrupt seed43 sealed artifact: {rel}')
    return root, work, seal


def load_seed43_rag(dataset: str):
    os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
    from src.proprag.PropRAG import PropRAG
    from src.proprag.utils.config_utils import BaseConfig
    from src.proprag.utils.misc_utils import compute_mdhash_id

    root, work, _ = verify_seed43_index(dataset)
    cfg = BaseConfig(
        save_dir=str(root),
        dataset=None,
        llm_name=LLM_MODEL,
        llm_base_url=LLM_BASE,
        embedding_model_name=EMB_MODEL,
        embedding_base_url=EMB_BASE,
        embedding_api_key='EMPTY',
        embedding_dim=1024,
        embedding_batch_size=64,
        embedding_return_as_normalized=True,
        synonymy_edge_topk=16,
        synonymy_edge_sim_threshold=0.8,
        force_index_from_scratch=False,
        save_openie=False,
        use_propositions=True,
        beam_width=4,
        max_path_length=3,
        second_stage_filter_k=40,
        retrieval_top_k=20,
        qa_top_k=5,
    )
    cfg.api_key = 'EMPTY'
    rag = PropRAG(global_config=cfg)
    if Path(rag.working_dir) != work:
        raise RuntimeError(f'index path mismatch: {rag.working_dir} != {work}')
    docs = json.loads((root / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs']
    rag.openie_info = docs
    rag.chunk_propositions = {compute_mdhash_id(d['passage'], 'chunk-'): d['propositions'] for d in docs}
    rag.proposition_to_passages = defaultdict(set)
    rag.proposition_to_entities_map = {}
    for d in docs:
        ck = compute_mdhash_id(d['passage'], 'chunk-')
        for prop in d['propositions']:
            pk = compute_mdhash_id(prop['text'], 'proposition-')
            rag.proposition_to_passages[pk].add(ck)
            rag.proposition_to_entities_map[pk] = prop['entities']
    rag.prepare_retrieval_objects()
    return rag


def run_retrieval_arm(args) -> None:
    out = args.output.resolve()
    if not out.is_relative_to(RESULTS_ROOT.resolve()):
        raise SystemExit('output must reside under experiment/experiment_results/seed43-2x2/')
    n = {'smoke-1': 1, 'smoke-100': 100, 'full': 1000}[args.stage]
    items = seed43_queries(args.dataset, n)
    ids_hash = hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()
    qfile = SEED43_Q_ROOT / args.dataset / 'seed43-archive.queries.jsonl'
    idx_root, _, seal = verify_seed43_index(args.dataset)

    opener = build_opener(ProxyHandler({}), NoRedirect())
    verify_endpoints(opener)

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    items_dir = out / 'items'
    items_dir.mkdir(parents=True, exist_ok=True)

    rag = load_seed43_rag(args.dataset)
    use_a = args.arm in ('A', 'AB')
    use_b = args.arm in ('B', 'AB')
    sources = provenance(rag.openie_info) if use_b else {}

    def count_prompt(prompt):
        payload = {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                   "chat_template_kwargs": {"enable_thinking": False}}
        req = Request(TOKENIZER + "/tokenize", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with opener.open(req, timeout=180) as resp:
            return int(json.load(resp)["count"])
    rag.global_config.second_stage_filter_k = 0 if use_a else 40

    emb_model = rag.embedding_model
    raw_create = emb_model.client.embeddings.create
    emb_events_ctx: ContextVar[list[dict] | None] = ContextVar('s43_emb_events', default=None)

    def metered_create(**kwargs):
        ev_list = emb_events_ctx.get()
        if ev_list is None:
            raise RuntimeError('unattributed embedding call')
        t0 = time.perf_counter()
        resp = raw_create(**kwargs)
        elapsed = time.perf_counter() - t0
        if resp.model != EMB_MODEL or resp.usage is None:
            raise ValueError('unexpected embedding model or missing usage')
        inp = kwargs.get('input')
        ev_list.append({
            'kind': 'embedding',
            'model': EMB_MODEL,
            'batch_size': 1 if isinstance(inp, str) else len(inp),
            'input_tokens': int(resp.usage.prompt_tokens),
            'seconds': round(elapsed, 6),
        })
        return resp

    emb_model.client.embeddings.create = metered_create
    reuse_wrapper = QueryEmbeddingReuse(emb_model.batch_encode)
    emb_model.batch_encode = reuse_wrapper

    manifest = {
        'schema': 'seed43-proprag-2x2-v1',
        'split': 'seed43',
        'arm': args.arm,
        'dataset': args.dataset,
        'stage': args.stage,
        'requested': n,
        'budget_k': args.k,
        'ordered_ids_sha256': ids_hash,
        'runtime_query_file': str(qfile),
        'runtime_query_sha256': sha(qfile),
        'sealed_index_sha256': sha(idx_root / 'SEALED.json'),
        'commit': commit,
        'workers': args.workers,
        'flags': {'module_a_inmem_reuse': use_a, 'module_b_swap': use_b, 'second_stage_filter_k': 0 if use_a else 40},
        'runtime_gold_access': 'none',
        'status': 'running',
        'started_at': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    def call_reader(prompt: str) -> tuple[str, dict, float]:
        payload = {
            'model': LLM_MODEL,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0,
            'max_tokens': 4000,
            'enable_thinking': False,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        body = json.dumps(payload).encode('utf8')
        last_err = None
        for attempt in range(3):
            try:
                req = Request(f'{LLM_BASE}/chat/completions', body, {'Content-Type': 'application/json'})
                t0 = time.perf_counter()
                with opener.open(req, timeout=180) as resp:
                    reply = json.load(resp)
                elapsed = time.perf_counter() - t0
                choice = reply['choices'][0]
                if reply.get('model') != LLM_MODEL:
                    raise ValueError(f'unexpected model {reply.get("model")}')
                text = choice['message'].get('content') or ''
                if '<think>' in text and '</think>' in text:
                    text = text.split('</think>', 1)[-1].strip()
                answer = text.split('Answer:', 1)[-1].strip() if 'Answer:' in text else text.strip()
                usage = reply['usage']
                return answer, {
                    'prompt_tokens': int(usage['prompt_tokens']),
                    'completion_tokens': int(usage['completion_tokens']),
                    'total_tokens': int(usage['total_tokens']),
                    'finish_reason': choice.get('finish_reason'),
                    'raw_head': text[:160],
                    'raw_tail': text[-160:],
                    'attempts': attempt + 1,
                }, elapsed
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f'reader failed: {last_err!r}')

    def run_one(item: dict) -> str | None:
        qid = item['id']
        item_path = items_dir / f'{qid}.json'
        if item_path.exists():
            try:
                ex = json.loads(item_path.read_text(encoding='utf8'))
                if ex.get('status') == 'success' and ex.get('id') == qid:
                    return None
            except Exception:  # noqa: BLE001
                pass
        diag: dict = {}
        try:
            q = item['question']
            emb_events: list[dict] = []
            tok = emb_events_ctx.set(emb_events)
            t0 = time.perf_counter()
            try:
                t_r0 = time.perf_counter()
                with reuse_wrapper.query(q, enabled=use_a):
                    ids, scores, paths, entities, _ = rag.graph_search_with_proposition_entities(
                        q,
                        link_top_k=rag.global_config.linking_top_k,
                        passage_node_weight=rag.global_config.passage_node_weight,
                        two_stage_processing=True,
                        focus_top_k=50,
                    )
                ret_sec = time.perf_counter() - t_r0
            finally:
                emb_events_ctx.reset(tok)

            retrieved_keys = [rag.passage_node_keys[int(i)] for i in ids[:50]]
            qa_keys = retrieved_keys[:args.k]
            prompt = READER_PROMPT.substitute(
                passages=''.join(f'Wikipedia Title: {kk.removeprefix("chunk-")}\n\n' for kk in qa_keys),
                question=q,
            )
            expected_prompt_tokens = None
            sel_start = time.perf_counter()
            if use_b:
                addition, victims, _ = propose_c11_swaps(retrieved_keys, q, paths, sources, args.k)
                if addition is not None and victims:
                    budget_tokens = count_prompt(prompt)
                    expected_prompt_tokens = budget_tokens
                    for i in victims:
                        candidate = list(qa_keys)
                        candidate[i] = addition
                        candidate_prompt = render_prompt(candidate, q)
                        n_tokens = count_prompt(candidate_prompt)
                        if n_tokens <= budget_tokens:
                            qa_keys, prompt = candidate, candidate_prompt
                            expected_prompt_tokens = n_tokens
                            break
            selection_sec = time.perf_counter() - sel_start if use_b else 0.0
            answer, qa_usage, qa_sec = call_reader(prompt)
            diag = {
                'finish_reason': qa_usage['finish_reason'],
                'answer_chars': len(answer or ''),
                'answer_head': (answer or '')[:300],
                'prompt_tokens': qa_usage['prompt_tokens'],
                'completion_tokens': qa_usage['completion_tokens'],
                'max_tokens': 4000,
            }
            if qa_usage['prompt_tokens'] <= 0:
                raise ValueError('Incomplete reader output')
            if not answer and qa_usage['finish_reason'] == 'stop':
                raise ValueError('Empty reader output')
            degenerate = qa_usage['finish_reason'] != 'stop'
            if degenerate:
                answer = ''
            if expected_prompt_tokens is not None and qa_usage['prompt_tokens'] != expected_prompt_tokens:
                raise ValueError('Tokenizer and reader disagree')
            e2e_sec = time.perf_counter() - t0
            emb_toks = sum(e['input_tokens'] for e in emb_events)
            atomic(item_path, {
                'status': 'success',
                'id': qid,
                'question': q,
                'arm': args.arm,
                'budget_k': args.k,
                'qa_context_keys': qa_keys,
                'retrieved_passage_keys': retrieved_keys,
                'retrieved_scores': [float(x) for x in scores[:50]],
                'retrieval': {'paths': paths, 'fallback': None},
                'answer': answer,
                'cost': {
                    'embedding': {'calls': len(emb_events), 'input_tokens': emb_toks},
                    'llm': {
                        'calls': 1,
                        'input_tokens': qa_usage['prompt_tokens'],
                        'output_tokens': qa_usage['completion_tokens'],
                        'total_tokens': qa_usage['total_tokens'],
                    },
                    'total_tokens': emb_toks + qa_usage['total_tokens'],
                },
                'latency': {
                    'retrieval_seconds': round(ret_sec, 6),
                    'qa_seconds': round(qa_sec, 6),
                    'selection_seconds': round(selection_sec, 6),
                    'end_to_end_seconds': round(e2e_sec, 6),
                },
                'runtime_gold_access': 'none',
                'reader': {'finish_reason': qa_usage['finish_reason'], 'degenerate': degenerate},
            })
            return None
        except Exception as exc:  # noqa: BLE001
            atomic(out / 'failed' / f'{qid}.json', {'id': qid, 'error': repr(exc), 'diagnostics': diag})
            return qid

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [x for x in pool.map(run_one, items) if x is not None]
    if failed:
        manifest.update(status='failed', failed_ids=failed)
        atomic(out / 'run-manifest.json', manifest)
        raise RuntimeError(f'{len(failed)} items failed: {failed[:5]}')
    manifest.update(status='complete', completed=n, ended_at=time.time())
    atomic(out / 'run-manifest.json', manifest)
    atomic(out / 'closed.json', {'status': 'closed', 'requested': n, 'completed': n, 'failed': 0, 'runtime_gold_access': 'none'})


def run_swap_arm(args) -> None:
    out = args.output.resolve()
    if not out.is_relative_to(RESULTS_ROOT.resolve()):
        raise SystemExit('output must reside under experiment/experiment_results/seed43-2x2/')
    source = args.source.resolve()
    n = {'smoke-1': 1, 'smoke-100': 100, 'full': 1000}[args.stage]
    items = seed43_queries(args.dataset, n)
    ids_hash = hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()
    idx_root, _, _ = verify_seed43_index(args.dataset)
    sources = provenance(json.loads((idx_root / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs'])

    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url: str, payload: dict | None = None) -> dict:
        req = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode('utf8'), {'Content-Type': 'application/json'}
        )
        with opener.open(req, timeout=180) as resp:
            return json.load(resp)

    for ep in (LLM_BASE, TOKENIZER + '/v1'):
        if LLM_MODEL not in {x['id'] for x in rpc(ep + '/models')['data']}:
            raise ValueError(f'model mismatch on {ep}')

    (out / 'items').mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    manifest = {
        'schema': 'seed43-proprag-2x2-swap-v1',
        'split': 'seed43',
        'arm': args.arm,
        'dataset': args.dataset,
        'stage': args.stage,
        'requested': n,
        'budget_k': args.k,
        'source': str(source),
        'ordered_ids_sha256': ids_hash,
        'commit': commit,
        'workers': args.workers,
        'runtime_gold_access': 'none',
        'status': 'running',
        'started_at': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    def process_one(q: dict) -> str | None:
        qid = q['id']
        item_path = out / 'items' / f'{qid}.json'
        if item_path.exists():
            try:
                ex = json.loads(item_path.read_text(encoding='utf8'))
                if ex.get('status') == 'success' and ex.get('id') == qid:
                    return None
            except Exception:  # noqa: BLE001
                pass
        try:
            src_path = source / 'items' / f'{qid}.json'
            x = json.loads(src_path.read_text(encoding='utf8'))
            k = int(x['budget_k'])
            ranking, original = x['retrieved_passage_keys'], x['qa_context_keys']
            old_count = int(x['cost']['llm']['input_tokens'])
            addition, victims, reason = propose_c11_swaps(ranking, q['question'], x['retrieval']['paths'], sources, k)
            proposed = addition is not None and len(victims) > 0
            chosen_ctx = original
            chosen_payload = None
            chosen_count = old_count
            chosen_victim = None
            if proposed:
                for v_idx in victims:
                    cand = list(original)
                    cand[v_idx] = addition
                    body = {
                        'model': LLM_MODEL,
                        'messages': [{'role': 'user', 'content': render_prompt(cand, q['question'])}],
                        'chat_template_kwargs': {'enable_thinking': False},
                    }
                    cnt = int(rpc(TOKENIZER + '/tokenize', body)['count'])
                    if cnt <= old_count:
                        chosen_ctx = cand
                        chosen_payload = body
                        chosen_count = cnt
                        chosen_victim = v_idx
                        break

            changed = chosen_victim is not None
            answer = x['answer']
            comp_toks = int(x['cost']['llm']['output_tokens'])
            qa_sec = x['latency']['qa_seconds']
            if changed:
                t0 = time.perf_counter()
                reply = rpc(LLM_BASE + '/chat/completions', dict(chosen_payload, temperature=0, max_tokens=4000, enable_thinking=False))
                qa_sec = time.perf_counter() - t0
                choice = reply['choices'][0]
                usage = reply['usage']
                content = choice['message'].get('content') or ''
                if choice.get('finish_reason') == 'stop' and content:
                    answer = content.split('Answer:', 1)[-1].strip()
                comp_toks = int(usage['completion_tokens'])

            emb_toks = int(x['cost']['embedding']['input_tokens'])
            atomic(item_path, {
                'status': 'success',
                'id': qid,
                'question': q['question'],
                'arm': args.arm,
                'budget_k': k,
                'qa_context_keys': chosen_ctx,
                'retrieved_passage_keys': ranking,
                'changed': changed,
                'proposed': proposed,
                'swap_reason': reason,
                'victim_rank': chosen_victim,
                'answer': answer,
                'cost': {
                    'embedding': x['cost']['embedding'],
                    'llm': {
                        'calls': 1,
                        'input_tokens': chosen_count,
                        'output_tokens': comp_toks,
                        'total_tokens': chosen_count + comp_toks,
                    },
                    'total_tokens': emb_toks + chosen_count + comp_toks,
                },
                'latency': {
                    'retrieval_seconds': x['latency']['retrieval_seconds'],
                    'qa_seconds': round(qa_sec, 6),
                    'end_to_end_seconds': round(x['latency']['retrieval_seconds'] + qa_sec, 6),
                },
                'runtime_gold_access': 'none',
            })
            return None
        except Exception as exc:  # noqa: BLE001
            atomic(out / 'failed' / f'{qid}.json', {'id': qid, 'error': repr(exc)})
            return qid

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failed = [x for x in pool.map(process_one, items) if x is not None]
    if failed:
        manifest.update(status='failed', failed_ids=failed)
        atomic(out / 'run-manifest.json', manifest)
        raise RuntimeError(f'{len(failed)} items failed: {failed[:5]}')
    manifest.update(status='complete', completed=n, ended_at=time.time())
    atomic(out / 'run-manifest.json', manifest)
    atomic(out / 'closed.json', {'status': 'closed', 'requested': n, 'completed': n, 'failed': 0, 'runtime_gold_access': 'none'})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=('H0', 'A', 'B', 'AB'), required=True)
    ap.add_argument('--dataset', choices=DATASETS, required=True)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100', 'full'), required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--live-swap', action='store_true', help='Execute retrieval, selection and reading within one wall-clock request')
    ap.add_argument('--source', type=Path, help='Frozen H0 (for B) or A (for AB) output dir')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()

    if args.live_swap and args.source is not None:
        ap.error('--live-swap does not accept a replay source')
    if args.arm in ('H0', 'A') or args.live_swap:
        run_retrieval_arm(args)
    else:
        if args.source is None:
            ap.error('--source is required for arms B and AB')
        run_swap_arm(args)


if __name__ == '__main__':
    main()
