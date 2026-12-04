#!/usr/bin/env python3
"""Candidate C7: Entity-specificity (1 / ent_doc_freq) PPR weighting + C5 query embedding reuse.

Uses one dataset-local shared read-only sealed PropRAG index with --workers=10
concurrent query execution and zero global query locks. Gold is never read at runtime.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
from string import Template
import subprocess
import sys
import threading
import time
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from query_embedding_reuse import QueryEmbeddingReuse
from replay_embedding_reuse_causal import EMB_BASE, EMB_MODEL, LLM_BASE, LLM_MODEL, READER_PROMPT, load_h0_budgets, verify_endpoints
from runner_support import DATASETS, ROOT, atomic, index_fingerprint, load_rag, runtime_items, sha
from src.proprag.graph_beam_search import BeamSearchPathFinder
from src.proprag.utils.misc_utils import compute_mdhash_id, flatten_propositions, min_max_normalize


def build_ent_doc_freq(rag) -> dict[str, int]:
    """Compute corpus-only entity document frequency from sealed openie_info (no Gold)."""
    freq: dict[str, int] = defaultdict(int)
    for doc in rag.openie_info:
        seen = set()
        for prop in doc.get('propositions', []):
            for ent in prop.get('entities', []):
                seen.add(compute_mdhash_id(ent, prefix='entity-'))
        for ek in seen:
            freq[ek] += 1
    return dict(freq)


def specificity_graph_search(rag, ent_doc_freq: dict[str, int], query: str,
                             passage_node_weight: float = 0.05, focus_top_k: int = 50):
    """Two-stage PropRAG graph search with 1 / ent_doc_freq entity specificity weighting."""
    dpr_sorted_doc_ids, dpr_sorted_doc_scores = rag.dense_passage_retrieval(query, no_sort=True)
    n_verts = len(rag.graph.vs['name'])
    phrase_weights = np.zeros(n_verts)
    passage_weights = np.zeros(n_verts)

    beam_search = BeamSearchPathFinder(rag, beam_width=200, max_path_length=1, embedding_combination='average')
    paths, other_candidates, _ = beam_search.find_paths(query)
    paths = paths[:20]

    top_entities_and_scores = beam_search.get_entities_from_paths(paths)[:40]
    for entity_key, scores in top_entities_and_scores:
        if entity_key in rag.node_name_to_vertex_idx:
            phrase_id = rag.node_name_to_vertex_idx[entity_key]
            base_score = float(np.mean(scores)) if scores else 0.0
            df = max(1, ent_doc_freq.get(entity_key, 1))
            phrase_weights[phrase_id] = base_score / df

    if np.max(phrase_weights) > np.min(phrase_weights):
        phrase_weights = min_max_normalize(phrase_weights)

    for i, doc_id in enumerate(dpr_sorted_doc_ids):
        passage_node_key = rag.passage_node_keys[doc_id]
        if passage_node_key in rag.node_name_to_vertex_idx:
            passage_weights[rag.node_name_to_vertex_idx[passage_node_key]] = dpr_sorted_doc_scores[i] * passage_node_weight

    node_weights = phrase_weights + passage_weights
    if np.sum(node_weights) <= 0:
        sorted_dpr = np.argsort(dpr_sorted_doc_scores)[::-1]
        return sorted_dpr, dpr_sorted_doc_scores[sorted_dpr], paths[:5], top_entities_and_scores, other_candidates

    first_ppr_doc_ids, first_ppr_doc_scores, unsorted_first_ppr_doc_scores = rag.run_ppr(node_weights, damping=0.75)

    passage_key_to_idx = {key: idx for idx, key in enumerate(rag.passage_node_keys)}
    top_doc_keys = [rag.passage_node_keys[doc_id] for doc_id in first_ppr_doc_ids[:focus_top_k]]
    valid_top_doc_keys = [key for key in top_doc_keys if key in rag.node_name_to_vertex_idx]
    if not valid_top_doc_keys:
        return first_ppr_doc_ids, first_ppr_doc_scores, paths[:5], top_entities_and_scores, other_candidates

    top_propositions = flatten_propositions([rag.chunk_propositions[k] for k in valid_top_doc_keys if k in rag.chunk_propositions])
    top_proposition_keys = [compute_mdhash_id(prop['text'], prefix='proposition-') for prop in top_propositions]

    top_doc_vertices = [rag.node_name_to_vertex_idx[k] for k in valid_top_doc_keys]
    vertices_to_include = set(top_doc_vertices)
    for doc_vertex in top_doc_vertices:
        for neighbor in rag.graph.neighbors(doc_vertex, mode='all'):
            if rag.graph.vs[neighbor]['name'].startswith('entity-'):
                vertices_to_include.add(neighbor)

    subgraph = rag.graph.induced_subgraph(list(vertices_to_include))
    if subgraph.vcount() == 0:
        return first_ppr_doc_ids, first_ppr_doc_scores, paths[:5], top_entities_and_scores, other_candidates

    sub_name_to_idx = {node['name']: idx for idx, node in enumerate(subgraph.vs)}
    orig_to_sub = {rag.node_name_to_vertex_idx[name]: idx for name, idx in sub_name_to_idx.items() if name in rag.node_name_to_vertex_idx}
    sub_to_name = {idx: name for name, idx in sub_name_to_idx.items()}

    beam_search.active_graph = subgraph
    beam_search.beam_width = rag.global_config.beam_width
    beam_search.max_path_length = rag.global_config.max_path_length
    beam_search.second_stage_filter_k = rag.global_config.second_stage_filter_k
    beam_search.set_node_name_to_vertex_idx(sub_name_to_idx)
    beam_search.clear_caches()

    try:
        try:
            focused_paths, other_cand2, initial_paths2 = beam_search.find_paths(query, prop_set=top_proposition_keys)
            final_focused_paths = focused_paths[:5]
        except KeyError:
            return first_ppr_doc_ids, first_ppr_doc_scores, paths[:5], top_entities_and_scores, other_candidates

        focused_ents = beam_search.get_entities_from_paths(final_focused_paths)[:5]
        initial_ents = beam_search.get_entities_from_paths(initial_paths2)[:5]

        sub_pw = np.zeros(subgraph.vcount())
        init_sub_pw = np.zeros(subgraph.vcount())
        sub_doc_w = np.zeros(subgraph.vcount())

        for ek, scores in focused_ents:
            if ek in rag.node_name_to_vertex_idx and rag.node_name_to_vertex_idx[ek] in orig_to_sub:
                sv = orig_to_sub[rag.node_name_to_vertex_idx[ek]]
                df = max(1, ent_doc_freq.get(ek, 1))
                sub_pw[sv] = (float(np.max(scores)) if scores else 0.0) / df

        for ek, scores in initial_ents:
            if ek in rag.node_name_to_vertex_idx and rag.node_name_to_vertex_idx[ek] in orig_to_sub:
                sv = orig_to_sub[rag.node_name_to_vertex_idx[ek]]
                df = max(1, ent_doc_freq.get(ek, 1))
                init_sub_pw[sv] = (float(np.max(scores)) if scores else 0.0) / df

        if np.max(sub_pw) > np.min(sub_pw):
            sub_pw = min_max_normalize(sub_pw)
        if np.max(init_sub_pw) > np.min(init_sub_pw):
            init_sub_pw = min_max_normalize(init_sub_pw)
        sub_pw = np.max([sub_pw, init_sub_pw], axis=0)

        for i, doc_id in enumerate(dpr_sorted_doc_ids):
            pk = rag.passage_node_keys[doc_id]
            if pk in rag.node_name_to_vertex_idx and rag.node_name_to_vertex_idx[pk] in orig_to_sub:
                sv = orig_to_sub[rag.node_name_to_vertex_idx[pk]]
                sub_doc_w[sv] = dpr_sorted_doc_scores[i] * passage_node_weight

        sub_node_w = sub_pw + sub_doc_w
        if np.sum(sub_node_w) == 0:
            return first_ppr_doc_ids, first_ppr_doc_scores, paths[:5], top_entities_and_scores, other_candidates

        reset_sub = np.where(np.isnan(sub_node_w) | (sub_node_w < 0), 0, sub_node_w)
        sub_ppr = subgraph.personalized_pagerank(
            vertices=range(subgraph.vcount()),
            damping=0.45,
            directed=False,
            weights='weight',
            reset=reset_sub,
            implementation='prpack',
        )
        final_scores = unsorted_first_ppr_doc_scores.copy()
        lowest = min(sub_ppr) if sub_ppr else 0.0
        final_scores = final_scores * (lowest * 0.5)
        for sub_idx, score in enumerate(sub_ppr):
            name = sub_to_name.get(sub_idx, '')
            if name.startswith('chunk-') and name in passage_key_to_idx:
                final_scores[passage_key_to_idx[name]] = score

        final_ids = np.argsort(final_scores)[::-1]
        return final_ids, final_scores[final_ids], final_focused_paths, focused_ents, other_cand2
    finally:
        beam_search.clear_caches()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=DATASETS)
    ap.add_argument('output', type=Path)
    ap.add_argument('--stage', choices=('smoke-1', 'smoke-100'), required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-retries', type=int, default=2)
    args = ap.parse_args()

    out = args.output.resolve()
    owner_root = (ROOT / 'experiment/experiment_results/retrieval-specificity').resolve()
    if not out.is_relative_to(owner_root):
        ap.error('output must reside under experiment/experiment_results/retrieval-specificity/')

    n = 1 if args.stage == 'smoke-1' else 100
    items = runtime_items(args.dataset, n)
    ids_hash = hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()
    q_file = ROOT / 'experiment/shared/00_1000_query' / f'{args.dataset}.jsonl'
    h0_root, h0_manifest_sha, budgets = load_h0_budgets(args.dataset, items)

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = build_opener(ProxyHandler({}), NoRedirect())
    verify_endpoints(opener)

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    items_dir = out / 'items'
    items_dir.mkdir(parents=True, exist_ok=True)

    rag = load_rag(args.dataset)
    ent_doc_freq = build_ent_doc_freq(rag)

    emb_events: ContextVar[list[dict] | None] = ContextVar('c7_emb_events', default=None)
    raw_create = rag.embedding_model.client.embeddings.create

    def metered_create(**kwargs):
        t0 = time.perf_counter()
        resp = raw_create(**kwargs)
        elapsed = time.perf_counter() - t0
        if resp.model != EMB_MODEL or resp.usage is None:
            raise ValueError('unexpected embedding model or missing usage')
        ev = emb_events.get()
        if ev is not None:
            inp = kwargs.get('input')
            bs = 1 if isinstance(inp, str) else len(inp)
            ev.append({'batch_size': bs, 'input_tokens': int(resp.usage.prompt_tokens), 'seconds': round(elapsed, 6)})
        return resp

    rag.embedding_model.client.embeddings.create = metered_create
    reuse_wrapper = QueryEmbeddingReuse(rag.embedding_model.batch_encode)
    rag.embedding_model.batch_encode = reuse_wrapper

    manifest = {
        'schema': 'retrieval-specificity-c7-v1',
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
        'models': {
            'llm': {'model': LLM_MODEL, 'endpoint': LLM_BASE, 'temperature': 0, 'max_tokens': 4000, 'enable_thinking': False},
            'embedding': {'model': EMB_MODEL, 'endpoint': EMB_BASE, 'dim': 1024, 'normalized': True},
            'reranker': None,
        },
        'gold_loading': 'none_at_runtime',
        'gold_exposed_to_models': False,
        'gold_used_for_runtime_decisions': False,
        'runtime_gold_access': 'none',
        'planned_max_embedding_calls': 3 * n,
        'planned_max_llm_calls': n,
        'status': 'running',
        'started_at': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    active = 0
    max_active = 0
    lock = threading.Lock()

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
                    raise ValueError('unexpected LLM reply')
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
        raise RuntimeError(f'reader failed: {last_err!r}')

    def run_one(item: dict) -> str | None:
        nonlocal active, max_active
        qid = item['id']
        item_path = items_dir / f'{qid}.json'
        if item_path.exists():
            try:
                ex = json.loads(item_path.read_text(encoding='utf8'))
                if ex.get('status') == 'success' and ex.get('id') == qid and ex.get('question') == item['question']:
                    return None
            except Exception:  # noqa: BLE001
                pass

        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            q = item['question']
            k = budgets[qid]
            evs: list[dict] = []
            tok = emb_events.set(evs)
            try:
                t0 = time.perf_counter()
                with reuse_wrapper.query(q, enabled=True):
                    ids, scores, paths, entities, _ = specificity_graph_search(
                        rag, ent_doc_freq, q, passage_node_weight=rag.global_config.passage_node_weight, focus_top_k=50
                    )
                ret_sec = time.perf_counter() - t0
            finally:
                emb_events.reset(tok)

            rank50 = [int(x) for x in ids[:50]]
            retrieved_keys = [rag.passage_node_keys[idx] for idx in rank50]
            qa_keys = retrieved_keys[:k]
            passages_str = ''.join(f'Wikipedia Title: {kk.removeprefix("chunk-")}\n\n' for kk in qa_keys)
            prompt = READER_PROMPT.substitute(passages=passages_str, question=q)
            answer, qa_usage, qa_sec = call_reader(prompt)

            emb_toks = sum(e['input_tokens'] for e in evs)
            record = {
                'status': 'success',
                'query_id': qid,
                'id': qid,
                'method': 'C7_specificity_ppr_plus_c5_reuse',
                'question': q,
                'runtime_question': q,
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
                'cost': {
                    'embedding_calls': len(evs),
                    'embedding_input_tokens': emb_toks,
                    'llm_calls': 1,
                    'llm_prompt_tokens': qa_usage['prompt_tokens'],
                    'llm_completion_tokens': qa_usage['completion_tokens'],
                    'llm_total_tokens': qa_usage['total_tokens'],
                    'total_tokens': emb_toks + qa_usage['total_tokens'],
                    'events': evs,
                },
                'latency': {
                    'retrieval_sec': round(ret_sec, 6),
                    'qa_sec': round(qa_sec, 6),
                    'total_sec': round(ret_sec + qa_sec, 6),
                },
                'errors': [],
            }
            atomic(item_path, record)
            return None
        except Exception as exc:  # noqa: BLE001
            import traceback
            atomic(out / 'failed' / f'{qid}.json', {'id': qid, 'error': repr(exc), 'traceback': traceback.format_exc()})
            return qid
        finally:
            with lock:
                active -= 1

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            failures = [qid for qid in pool.map(run_one, items) if qid is not None]
        manifest['failed_ids'] = failures
        manifest['verified_max_concurrent_workers'] = max_active
        if failures:
            raise RuntimeError(f'{len(failures)} items failed')
        manifest['status'] = 'complete'
        manifest['completed'] = n
        atomic(out / 'closed.json', {'status': 'closed', 'requested': n, 'completed': n, 'failed': 0, 'runtime_gold_access': 'none'})
    except Exception as exc:  # noqa: BLE001
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        raise
    finally:
        manifest['ended_at'] = time.time()
        atomic(out / 'run-manifest.json', manifest)


if __name__ == '__main__':
    main()
