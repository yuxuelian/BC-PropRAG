#!/usr/bin/env python3
"""Live end-to-end evaluation of Candidate C7 (second_stage_filter_k=0 + QueryEmbeddingReuse).

Executes full two-stage PropRAG retrieval with in-memory proposition-embedding path
scoring (second_stage_filter_k=0) and request-local QueryEmbeddingReuse, followed by
the unchanged Qwen3.5-9B-AWQ-4bit reader under the exact H0 per-question budget K_q.
Uses one dataset-local shared read-only sealed index and --workers=10 concurrent
query workers with zero global locks. Gold is never accessed at runtime.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
from string import Template
import subprocess
import threading
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from query_embedding_reuse import QueryEmbeddingReuse
from replay_embedding_reuse_causal import (
    EMB_BASE,
    EMB_MODEL,
    LLM_BASE,
    LLM_MODEL,
    READER_PROMPT,
    NoRedirect,
    load_h0_budgets,
    verify_endpoints,
)
from runner_support import DATASETS, ROOT, atomic, index_fingerprint, load_rag, runtime_items, sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=DATASETS)
    ap.add_argument('output', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100', 'full'), required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-retries', type=int, default=2)
    args = ap.parse_args()

    out = args.output.resolve()
    owner_root = (ROOT / 'experiment/experiment_results/inmem-path-c7').resolve()
    if not out.is_relative_to(owner_root):
        ap.error('output must reside under experiment/experiment_results/inmem-path-c7/')
    if args.workers < 1:
        ap.error('--workers must be >= 1')

    n = {'smoke-1': 1, 'smoke-100': 100, 'full': 1000}[args.stage]
    items = runtime_items(args.dataset, n)
    ids_hash = hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()
    q_file = ROOT / 'experiment/shared/00_1000_query' / f'{args.dataset}.jsonl'
    h0_root, h0_manifest_sha, budgets = load_h0_budgets(args.dataset, items)

    opener = build_opener(ProxyHandler({}), NoRedirect())
    verify_endpoints(opener)

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    items_dir = out / 'items'
    items_dir.mkdir(parents=True, exist_ok=True)

    rag = load_rag(args.dataset)
    rag.global_config.second_stage_filter_k = 0

    emb_model = rag.embedding_model
    raw_create = emb_model.client.embeddings.create
    emb_events_ctx: ContextVar[list[dict] | None] = ContextVar('c7_emb_events', default=None)

    def metered_create(**kwargs):
        ev_list = emb_events_ctx.get()
        if ev_list is None:
            raise RuntimeError('unattributed embedding call outside question context')
        t0 = time.perf_counter()
        resp = raw_create(**kwargs)
        elapsed = time.perf_counter() - t0
        if resp.model != EMB_MODEL or resp.usage is None:
            raise ValueError('unexpected embedding model or missing usage')
        inp = kwargs.get('input')
        bsz = 1 if isinstance(inp, str) else len(inp)
        ev_list.append({
            'kind': 'embedding',
            'model': EMB_MODEL,
            'batch_size': bsz,
            'input_tokens': int(resp.usage.prompt_tokens),
            'seconds': round(elapsed, 6),
        })
        return resp

    emb_model.client.embeddings.create = metered_create
    reuse_wrapper = QueryEmbeddingReuse(emb_model.batch_encode)
    emb_model.batch_encode = reuse_wrapper

    manifest = {
        'schema': 'proprag-candidate-c7-v1',
        'candidate_id': 'C7',
        'candidate_commit': commit,
        'rollback_baseline': 'd09b903',
        'parent_champion': 'aligned-main-v1',
        'dataset': args.dataset,
        'stage': args.stage,
        'requested': n,
        'ordered_ids_sha256': ids_hash,
        'runtime_query_file': str(q_file),
        'runtime_query_sha256': sha(q_file),
        'baseline_snapshot_id': f'aligned-main-v1/{args.dataset}/full',
        'baseline_root': str(h0_root),
        'baseline_manifest_sha256': h0_manifest_sha,
        'index_fingerprint': index_fingerprint(args.dataset),
        'index_access': 'one_dataset_local_shared_read_only_instance',
        'configured_workers': args.workers,
        'candidate_flags': {
            'query_embedding_reuse': True,
            'second_stage_filter_k': 0,
            'beam_width': rag.global_config.beam_width,
            'max_path_length': rag.global_config.max_path_length,
            'focus_top_k': 50,
        },
        'models': {
            'llm': {'model': LLM_MODEL, 'endpoint': LLM_BASE, 'temperature': 0, 'max_tokens': 4000, 'enable_thinking': False},
            'embedding': {'model': EMB_MODEL, 'endpoint': EMB_BASE, 'dim': 1024, 'normalized': True},
            'reranker': None,
        },
        'cost_scope': 'full live online pipeline, per question, HTTP-layer metered',
        'gold_loading': 'none_at_runtime',
        'gold_exposed_to_models': False,
        'gold_used_for_runtime_decisions': False,
        'runtime_gold_access': 'none',
        'planned_max_embedding_calls': n,
        'planned_max_llm_calls': n,
        'max_retries': args.max_retries,
        'status': 'running',
        'started_at': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    active_workers = 0
    max_concurrent_seen = 0
    conc_lock = threading.Lock()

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
        for attempt in range(args.max_retries + 1):
            try:
                req = Request(f'{LLM_BASE}/chat/completions', body, {'Content-Type': 'application/json'})
                t0 = time.perf_counter()
                with opener.open(req, timeout=120) as resp:
                    reply = json.load(resp)
                elapsed = time.perf_counter() - t0
                choice = reply['choices'][0]
                if reply.get('model') != LLM_MODEL or choice.get('finish_reason') != 'stop':
                    raise ValueError(f'unexpected LLM reply: {reply.get("model")} / {choice.get("finish_reason")}')
                text = choice['message'].get('content') or ''
                if '<think>' in text and '</think>' in text:
                    text = text.split('</think>', 1)[-1].strip()
                answer = text.split('Answer:', 1)[-1].strip() if 'Answer:' in text else text.strip()
                usage = reply['usage']
                return answer, {
                    'prompt_tokens': int(usage['prompt_tokens']),
                    'completion_tokens': int(usage['completion_tokens']),
                    'total_tokens': int(usage['total_tokens']),
                    'attempts': attempt + 1,
                }, elapsed
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < args.max_retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f'reader failed after retries: {last_err!r}')

    def run_one(item: dict) -> str | None:
        nonlocal active_workers, max_concurrent_seen
        qid = item['id']
        item_path = items_dir / f'{qid}.json'
        if item_path.exists():
            try:
                existing = json.loads(item_path.read_text(encoding='utf8'))
                if existing.get('status') == 'success' and existing.get('id') == qid and existing.get('question') == item['question']:
                    return None
            except Exception:  # noqa: BLE001
                pass

        with conc_lock:
            active_workers += 1
            if active_workers > max_concurrent_seen:
                max_concurrent_seen = active_workers
        try:
            question = item['question']
            k = budgets[qid]
            emb_events: list[dict] = []
            tok = emb_events_ctx.set(emb_events)
            t_start = time.perf_counter()
            try:
                t_ret0 = time.perf_counter()
                with reuse_wrapper.query(question, enabled=True):
                    ids, scores, paths, entities, _ = rag.graph_search_with_proposition_entities(
                        question,
                        link_top_k=rag.global_config.linking_top_k,
                        passage_node_weight=rag.global_config.passage_node_weight,
                        two_stage_processing=True,
                        focus_top_k=50,
                    )
                ret_sec = time.perf_counter() - t_ret0
            finally:
                emb_events_ctx.reset(tok)

            retrieved_keys = [rag.passage_node_keys[int(i)] for i in ids[:50]]
            if len(retrieved_keys) < k:
                raise RuntimeError(f'Ranking shorter than budget_k={k} on {qid}')
            qa_keys = retrieved_keys[:k]
            passages_str = ''.join(f'Wikipedia Title: {kk.removeprefix("chunk-")}\n\n' for kk in qa_keys)
            prompt = READER_PROMPT.substitute(passages=passages_str, question=question)
            answer, qa_usage, qa_sec = call_reader(prompt)
            e2e_sec = time.perf_counter() - t_start

            emb_toks = sum(e['input_tokens'] for e in emb_events)
            record = {
                'status': 'success',
                'query_id': qid,
                'id': qid,
                'method': 'C7_in_memory_path_scoring',
                'question': question,
                'runtime_question': question,
                'gold_access': 'none_at_runtime',
                'runtime_gold_access': 'none',
                'budget_k': k,
                'qa_context_keys': qa_keys,
                'retrieved_passage_keys': retrieved_keys,
                'retrieved_scores': [float(x) for x in scores[:50]],
                'retrieval': {
                    'paths': paths,
                    'entities': [(str(ek), [float(v) for v in vs]) for ek, vs in entities],
                    'fallback': None,
                },
                'answer': answer,
                'qa_usage_selfreported': qa_usage,
                'cost': {
                    'embedding': {'calls': len(emb_events), 'input_tokens': emb_toks},
                    'reranker': {'calls': 0, 'input_tokens': 0},
                    'llm': {
                        'calls': 1,
                        'input_tokens': qa_usage['prompt_tokens'],
                        'output_tokens': qa_usage['completion_tokens'],
                        'total_tokens': qa_usage['total_tokens'],
                    },
                    'total_tokens': emb_toks + qa_usage['total_tokens'],
                    'events': emb_events + [{
                        'kind': 'llm',
                        'model': LLM_MODEL,
                        'input_tokens': qa_usage['prompt_tokens'],
                        'output_tokens': qa_usage['completion_tokens'],
                        'seconds': round(qa_sec, 6),
                    }],
                },
                'latency': {
                    'retrieval_seconds': round(ret_sec, 6),
                    'embedding_http_seconds': round(sum(e['seconds'] for e in emb_events), 6),
                    'qa_http_seconds': round(qa_sec, 6),
                    'end_to_end_seconds': round(e2e_sec, 6),
                },
                'elapsed_seconds': round(e2e_sec, 6),
                'errors': [],
            }
            atomic(item_path, record)
            return None
        except Exception as exc:  # noqa: BLE001
            import traceback
            atomic(out / 'failed' / f'{qid}.json', {
                'id': qid,
                'error': repr(exc),
                'traceback': traceback.format_exc(),
            })
            return qid
        finally:
            with conc_lock:
                active_workers -= 1

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            failures = [qid for qid in pool.map(run_one, items) if qid is not None]
        manifest['failed_ids'] = failures
        manifest['verified_max_concurrent_workers'] = max_concurrent_seen
        if failures:
            raise RuntimeError(f'{len(failures)} items failed: {failures[:5]}')

        done = []
        for item in items:
            rec = json.loads((items_dir / f"{item['id']}.json").read_text(encoding='utf8'))
            if rec.get('status') != 'success' or rec.get('id') != item['id']:
                raise RuntimeError(f"Reconciliation failed on {item['id']}")
            done.append(rec)

        manifest.update(
            status='complete',
            completed=len(done),
            actual_embedding_calls=sum(r['cost']['embedding']['calls'] for r in done),
            actual_llm_calls=sum(r['cost']['llm']['calls'] for r in done),
        )
        atomic(out / 'closed.json', {
            'status': 'closed',
            'requested': n,
            'completed': len(done),
            'failed': 0,
            'runtime_gold_access': 'none',
        })
    except Exception as exc:  # noqa: BLE001
        manifest.update(status='failed', error=repr(exc))
        raise
    finally:
        manifest['ended_at'] = time.time()
        atomic(out / 'run-manifest.json', manifest)


if __name__ == '__main__':
    main()
