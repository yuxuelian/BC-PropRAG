#!/usr/bin/env python3
"""Strict causal evaluation of request-local query embedding reuse (Candidate C5).

For each canonical question (processed concurrently with --workers=10 against one
dataset-local shared read-only sealed PropRAG index and zero global locks):
1. A question-local deterministic embedding oracle resolves each unique batch of
   texts once via the live loopback bge-m3 endpoint and discards the map as soon
   as the question finishes (never shared across questions).
2. Both control (reuse disabled) and candidate (QueryEmbeddingReuse enabled)
   execute full two-stage PropRAG retrieval against that identical question-local
   oracle, metering exact embedding calls and prompt tokens per arm.
3. Exact equality of top-50 passage ranking, scores, focused paths, and top-K_q
   reader context is asserted on every item before reader execution.
4. One live reader call (Qwen3.5-9B-AWQ-4bit, temperature=0, enable_thinking=False)
   produces the end-to-end answer for the verified identical top-K_q context.
Gold answers and Gold evidence are never read at runtime.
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
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

from query_embedding_reuse import QueryEmbeddingReuse
from runner_support import DATASETS, ROOT, atomic, index_fingerprint, load_rag, runtime_items, sha

LLM_BASE = 'http://127.0.0.1:9999/v1'
LLM_MODEL = 'Qwen3.5-9B-AWQ-4bit'
EMB_BASE = 'http://127.0.0.1:12001/v1'
EMB_MODEL = 'bge-m3'
READER_PROMPT = Template(
    'Use the following retrieved Wikipedia passages to answer the question. '
    'Return only `Answer: <concise answer>`.\n\n${passages}Question: $question\nAnswer:'
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def verify_endpoints(opener) -> None:
    with opener.open(f'{LLM_BASE}/models', timeout=5) as resp:
        models = {d['id'] for d in json.load(resp)['data']}
        if LLM_MODEL not in models:
            raise RuntimeError(f'LLM model mismatch: {models}')
    with opener.open(f'{EMB_BASE}/models', timeout=5) as resp:
        models = {d['id'] for d in json.load(resp)['data']}
        if EMB_MODEL not in models:
            raise RuntimeError(f'Embedding model mismatch: {models}')


def load_h0_budgets(dataset: str, items: list[dict]) -> tuple[Path, str, dict[str, int]]:
    h0_root = ROOT / 'experiment/experiment_results/aligned-main-v1' / dataset / 'full'
    h0_manifest_path = h0_root / 'run-manifest.json'
    h0_manifest = json.loads(h0_manifest_path.read_text(encoding='utf8'))
    all_1000 = runtime_items(dataset, 1000)
    full_ids_hash = hashlib.sha256('\n'.join(x['id'] for x in all_1000).encode()).hexdigest()
    if h0_manifest.get('status') != 'complete' or h0_manifest.get('ordered_ids_sha256') != full_ids_hash:
        raise ValueError(f'H0 baseline manifest invalid for {dataset}')
    index_root = ROOT / 'experiment/shared/02_indexs' / dataset
    if sha(index_root / 'SEALED.json') != h0_manifest['index_fingerprint']['sealed_sha256']:
        raise ValueError(f'H0 sealed index hash mismatch for {dataset}')
    budgets: dict[str, int] = {}
    for item in items:
        qid = item['id']
        rec = json.loads((h0_root / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        if rec.get('status') != 'success' or rec.get('id') != qid or rec.get('question') != item['question']:
            raise ValueError(f'H0 item mismatch for {qid}')
        k = int(rec['budget_k'])
        if k <= 0 or len(rec['qa_context_keys']) != k:
            raise ValueError(f'Invalid budget_k for {qid}: {k}')
        budgets[qid] = k
    return h0_root, sha(h0_manifest_path), budgets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=DATASETS)
    ap.add_argument('output', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100', 'full'), required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-retries', type=int, default=2)
    args = ap.parse_args()

    out = args.output.resolve()
    owner_root = (ROOT / 'experiment/experiment_results/embedding-reuse').resolve()
    if not out.is_relative_to(owner_root):
        ap.error('output must reside under experiment/experiment_results/embedding-reuse/')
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
    emb_model = rag.embedding_model
    raw_create = emb_model.client.embeddings.create

    # Question-local context: (oracle_dict, arm_events_list, allow_live_fetch_bool)
    q_ctx: ContextVar[tuple[dict, list[dict], bool] | None] = ContextVar('c5_q_ctx', default=None)

    class OracleResponse:
        def __init__(self, vectors: list[list[float]], prompt_tokens: int):
            self.model = EMB_MODEL
            self.usage = type('Usage', (), {'prompt_tokens': prompt_tokens, 'total_tokens': prompt_tokens})()
            self.data = [type('Item', (), {'embedding': v})() for v in vectors]

    def deterministic_create(**kwargs):
        ctx = q_ctx.get()
        if ctx is None:
            raise RuntimeError('embedding request outside question context')
        oracle, arm_events, allow_live = ctx
        inp = kwargs.get('input')
        key = (inp,) if isinstance(inp, str) else tuple(inp)
        live_hit = False
        t0 = time.perf_counter()
        if key not in oracle:
            if not allow_live:
                raise RuntimeError('reuse arm requested uncached embedding batch not seen in control')
            resp = raw_create(**kwargs)
            elapsed = time.perf_counter() - t0
            if resp.model != EMB_MODEL or resp.usage is None:
                raise ValueError('unexpected embedding model or missing usage')
            vecs = [list(item.embedding) for item in resp.data]
            toks = int(resp.usage.prompt_tokens)
            oracle[key] = (vecs, toks, elapsed)
            live_hit = True
        vecs, toks, live_sec = oracle[key]
        arm_events.append({
            'batch_size': len(key),
            'input_tokens': toks,
            'live_http_fetched': live_hit,
            'live_http_seconds': round(live_sec, 6),
        })
        return OracleResponse(vecs, toks)

    emb_model.client.embeddings.create = deterministic_create
    reuse_wrapper = QueryEmbeddingReuse(emb_model.batch_encode)
    emb_model.batch_encode = reuse_wrapper

    manifest = {
        'schema': 'embedding-reuse-causal-c5-v1',
        'candidate_id': 'C5',
        'candidate_commit': commit,
        'rollback_baseline': 'b2bd2f9',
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
        'models': {
            'llm': {'model': LLM_MODEL, 'endpoint': LLM_BASE, 'temperature': 0, 'max_tokens': 4000, 'enable_thinking': False},
            'embedding': {'model': EMB_MODEL, 'endpoint': EMB_BASE, 'dim': 1024, 'normalized': True},
            'reranker': None,
        },
        'cost_scope': 'per-question deterministic embedding oracle causal replay + live end-to-end reader QA',
        'latency_scope': 'live_retrieval_unique_http_seconds + live_qa_seconds under configured_workers concurrency',
        'gold_loading': 'none_at_runtime',
        'gold_exposed_to_models': False,
        'gold_used_for_runtime_decisions': False,
        'runtime_gold_access': 'none',
        'planned_max_embedding_calls': 3 * n,
        'planned_max_llm_calls': n,
        'max_retries': args.max_retries,
        'status': 'running',
        'started_at': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    active_lock_count = 0
    max_concurrent_seen = 0
    import threading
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
                    raise ValueError(f'unexpected LLM reply: model={reply.get("model")} finish={choice.get("finish_reason")}')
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
        nonlocal active_lock_count, max_concurrent_seen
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
            active_lock_count += 1
            if active_lock_count > max_concurrent_seen:
                max_concurrent_seen = active_lock_count
        try:
            question = item['question']
            k = budgets[qid]
            oracle: dict = {}

            # Arm 1: Control (reuse=False), populates unique question-local oracle entries
            ctrl_events: list[dict] = []
            tok = q_ctx.set((oracle, ctrl_events, True))
            try:
                t_ctrl = time.perf_counter()
                with reuse_wrapper.query(question, enabled=False):
                    c_ids, c_scores, c_paths, c_entities, _ = rag.graph_search_with_proposition_entities(
                        question,
                        link_top_k=rag.global_config.linking_top_k,
                        passage_node_weight=rag.global_config.passage_node_weight,
                        two_stage_processing=True,
                        focus_top_k=50,
                    )
                ctrl_compute_sec = time.perf_counter() - t_ctrl
            finally:
                q_ctx.reset(tok)

            # Arm 2: Candidate C5 (reuse=True), strictly consumes identical question-local oracle
            reuse_events: list[dict] = []
            tok = q_ctx.set((oracle, reuse_events, False))
            try:
                t_reuse = time.perf_counter()
                with reuse_wrapper.query(question, enabled=True):
                    r_ids, r_scores, r_paths, r_entities, _ = rag.graph_search_with_proposition_entities(
                        question,
                        link_top_k=rag.global_config.linking_top_k,
                        passage_node_weight=rag.global_config.passage_node_weight,
                        two_stage_processing=True,
                        focus_top_k=50,
                    )
                reuse_replay_sec = time.perf_counter() - t_reuse
            finally:
                q_ctx.reset(tok)

            c_rank = [int(x) for x in c_ids[:50]]
            r_rank = [int(x) for x in r_ids[:50]]
            c_sc = [float(x) for x in c_scores[:50]]
            r_sc = [float(x) for x in r_scores[:50]]
            scores_max_abs_diff = float(np.max(np.abs(np.asarray(c_sc) - np.asarray(r_sc)))) if c_sc else 0.0
            if c_rank != r_rank or c_paths != r_paths or scores_max_abs_diff >= 1e-9:
                raise RuntimeError(
                    f'Causal equivalence invariant violated on {qid}: '
                    f'rank_eq={c_rank == r_rank}, paths_eq={c_paths == r_paths}, max_score_diff={scores_max_abs_diff:.3e}'
                )

            retrieved_keys = [rag.passage_node_keys[idx] for idx in r_rank]
            if len(retrieved_keys) < k:
                raise RuntimeError(f'Ranking shorter than budget_k={k} on {qid}')
            qa_keys = retrieved_keys[:k]
            passages_str = ''.join(f'Wikipedia Title: {kk.removeprefix("chunk-")}\n\n' for kk in qa_keys)
            prompt = READER_PROMPT.substitute(passages=passages_str, question=question)
            prompt_sha = hashlib.sha256(prompt.encode('utf8')).hexdigest()

            answer, qa_usage, qa_sec = call_reader(prompt)
            live_unique_emb_sec = sum(ev['live_http_seconds'] for ev in reuse_events)

            record = {
                'status': 'success',
                'query_id': qid,
                'id': qid,
                'method': 'C5_query_embedding_reuse_causal',
                'question': question,
                'runtime_question': question,
                'gold_access': 'none_at_runtime',
                'runtime_gold_access': 'none',
                'budget_k': k,
                'qa_context_keys': qa_keys,
                'retrieved_passage_keys': retrieved_keys,
                'retrieved_scores': r_sc,
                'retrieval': {
                    'paths': r_paths,
                    'entities': [(str(ek), [float(v) for v in vs]) for ek, vs in r_entities],
                    'fallback': None,
                },
                'invariant_checks': {
                    'top50_ranking_exact_match': True,
                    'top50_scores_allclose_1e9': True,
                    'top50_scores_max_abs_diff': scores_max_abs_diff,
                    'paths_exact_match': True,
                    'qa_context_exact_match': True,
                    'reader_prompt_sha256': prompt_sha,
                },
                'control_cost': {
                    'embedding_calls': len(ctrl_events),
                    'embedding_input_tokens': sum(x['input_tokens'] for x in ctrl_events),
                    'llm_calls': 1,
                    'llm_prompt_tokens': qa_usage['prompt_tokens'],
                    'llm_completion_tokens': qa_usage['completion_tokens'],
                    'llm_total_tokens': qa_usage['total_tokens'],
                    'total_tokens': sum(x['input_tokens'] for x in ctrl_events) + qa_usage['total_tokens'],
                    'events': ctrl_events,
                },
                'reuse_cost': {
                    'embedding_calls': len(reuse_events),
                    'embedding_input_tokens': sum(x['input_tokens'] for x in reuse_events),
                    'llm_calls': 1,
                    'llm_prompt_tokens': qa_usage['prompt_tokens'],
                    'llm_completion_tokens': qa_usage['completion_tokens'],
                    'llm_total_tokens': qa_usage['total_tokens'],
                    'total_tokens': sum(x['input_tokens'] for x in reuse_events) + qa_usage['total_tokens'],
                    'events': reuse_events,
                },
                'answer': answer,
                'qa_usage': qa_usage,
                'latency': {
                    'control_retrieval_with_live_oracle_sec': round(ctrl_compute_sec, 6),
                    'reuse_replay_compute_sec': round(reuse_replay_sec, 6),
                    'reuse_live_embedding_http_sec': round(live_unique_emb_sec, 6),
                    'qa_live_http_sec': round(qa_sec, 6),
                    'reuse_end_to_end_live_sec': round(live_unique_emb_sec + reuse_replay_sec + qa_sec, 6),
                },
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
                active_lock_count -= 1

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            failures = [qid for qid in pool.map(run_one, items) if qid is not None]
        manifest['failed_ids'] = failures
        manifest['verified_max_concurrent_workers'] = max_concurrent_seen
        if failures:
            raise RuntimeError(f'{len(failures)} items failed: {failures[:5]}')

        completed_records = []
        for item in items:
            p = items_dir / f"{item['id']}.json"
            rec = json.loads(p.read_text(encoding='utf8'))
            if rec.get('status') != 'success' or rec.get('id') != item['id']:
                raise RuntimeError(f"Reconciliation failed on {item['id']}")
            completed_records.append(rec)

        manifest.update(
            status='complete',
            completed=len(completed_records),
            actual_live_embedding_calls=sum(
                sum(1 for e in r['control_cost']['events'] if e['live_http_fetched'])
                for r in completed_records
            ),
            actual_live_llm_calls=len(completed_records),
        )
        atomic(out / 'closed.json', {
            'status': 'closed',
            'requested': n,
            'completed': len(completed_records),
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
