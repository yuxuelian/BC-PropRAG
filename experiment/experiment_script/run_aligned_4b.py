#!/usr/bin/env python3
"""PropRAG with a per-question context budget K_q and full-pipeline cost metering.

K_q is the unique final context count of the BG-HippoRAG2 run for the same
question. PropRAG keeps its own retrieval (proposition-path beam search +
graph propagation) and its own QA prompt; only the number of ranked passages
handed to the QA call changes from 10 to K_q. Every embedding / reranker / LLM
request is metered per question at the HTTP layer. Gold is never read.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/home/kaibo/2t-home/all-paper/BG-HippoRAG2/BG-HippoRAG2-code/experiment/experiment_script/aligned-main')
import cost_meter  # noqa: E402
from runner_support_4b import ROOT, DATASETS, atomic, index_fingerprint, load_rag, runtime_items  # noqa: E402

BG_OUT = Path('/home/kaibo/all-paper/BG-HippoRAG2/BG-HippoRAG2-code/experiment/experiment_results/aligned-main-v1')
MODEL = 'Qwen3.5-4B-AWQ-4bit'
ENDPOINT = 'http://127.0.0.1:9999/v1'


def key(qid):
    return hashlib.sha256(str(qid).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=DATASETS, required=True)
    ap.add_argument('--stage', choices=['smoke-1', 'smoke-100', 'full'], required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--k-from', type=Path, required=True, help='BG dense-egr run root defining K_q')
    ap.add_argument('--reuse-prefix', type=Path)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-query-retries', type=int, default=3)
    a = ap.parse_args()
    n = {'smoke-1': 1, 'smoke-100': 100, 'full': 1000}[a.stage]
    out = a.output.resolve()
    out.relative_to((ROOT / 'experiment/experiment_results').resolve())
    items = runtime_items(a.dataset, 1000)[:n]
    ids_hash = hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()
    budgets = {}
    for x in items:
        bg = json.loads((a.k_from / 'items' / (key(x['id']) + '.json')).read_text())
        assert bg['status'] == 'success' and bg['id'] == x['id']
        budgets[x['id']] = len(dict.fromkeys(bg['context_ids']))
    result = out / 'items'
    result.mkdir(parents=True, exist_ok=True)
    if a.stage == 'full' and a.reuse_prefix:
        import shutil
        for x in items[:100]:
            src = a.reuse_prefix / 'items' / f"{x['id']}.json"
            dst = result / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            assert hashlib.sha256(src.read_bytes()).hexdigest() == hashlib.sha256(dst.read_bytes()).hexdigest()
    meter = cost_meter.Meter(f'{a.dataset}/PropRAG').install()
    rag = load_rag(a.dataset)
    startup_unattributed = meter.unattributed_calls
    meter.unattributed_calls = 0
    from openai import OpenAI
    client = OpenAI(base_url=ENDPOINT, api_key='EMPTY', timeout=6000, max_retries=0)
    manifest = {
        'schema': 'aligned-main-proprag-v1', 'dataset': a.dataset, 'stage': a.stage, 'requested': n,
        'ordered_ids_sha256': ids_hash, 'workers': a.workers, 'k_from': str(a.k_from),
        'index_fingerprint': index_fingerprint(a.dataset),
        'generation': {'endpoint': ENDPOINT, 'model': MODEL, 'temperature': 0, 'max_tokens': 4000, 'enable_thinking': False},
        'budget': 'QA reads the first K_q ranked passages, K_q = unique BG-HippoRAG2 final context count',
        'cost_scope': 'full online pipeline, per question, HTTP-layer metered',
        'runtime_gold_access': 'none', 'status': 'running', 'started': time.time(),
    }
    atomic(out / 'run-manifest.json', manifest)

    def one(item):
        qid = item['id']
        k = budgets[qid]
        with meter.question(qid):
            started = time.perf_counter()
            ids, scores, paths, entities, _ = rag.graph_search_with_proposition_entities(
                item['question'], link_top_k=rag.global_config.linking_top_k,
                passage_node_weight=rag.global_config.passage_node_weight, two_stage_processing=True, focus_top_k=50)
            keys = [rag.passage_node_keys[int(i)] for i in ids[:50]]
            assert len(keys) >= k, f'PropRAG ranking shorter than K for {qid}'
            passages = [rag.chunk_embedding_store.get_row(kk)['content'] for kk in keys[:k]]
            prompt = ('Use the following retrieved Wikipedia passages to answer the question. Return only `Answer: <concise answer>`.\n\n'
                      + ''.join(f'Wikipedia Title: {p}\n\n' for p in passages) + f'Question: {item["question"]}\nAnswer:')
            error = None
            for attempt in range(a.max_query_retries + 1):
                try:
                    response = client.chat.completions.create(
                        model=MODEL, messages=[{'role': 'user', 'content': prompt}], temperature=0, max_tokens=4000,
                        extra_body={'enable_thinking': False, 'chat_template_kwargs': {'enable_thinking': False}})
                    text = response.choices[0].message.content or ''
                    answer = text.split('Answer:', 1)[-1].strip() if 'Answer:' in text else text.strip()
                    qa_usage = {'prompt_tokens': response.usage.prompt_tokens, 'completion_tokens': response.usage.completion_tokens, 'attempts': attempt + 1}
                    break
                except Exception as exc:  # noqa: BLE001
                    error = exc
                    if attempt < a.max_query_retries:
                        time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f'query failed after retries: {qid}: {error!r}')
            elapsed = time.perf_counter() - started
        cost = meter.take(qid)
        assert cost['usage_missing'] == 0, f'missing usage for {qid}'
        atomic(result / f'{qid}.json', {
            'status': 'success', 'query_id': qid, 'id': qid, 'question': item['question'], 'answer': answer,
            'qa_usage_selfreported': qa_usage, 'budget_k': k, 'qa_context_keys': keys[:k], 'retrieved_passage_keys': keys,
            'retrieved_scores': [float(x) for x in scores[:50]],
            'retrieval': {'paths': paths, 'entities': [(str(kk), [float(v) for v in vs]) for kk, vs in entities]},
            'elapsed_seconds': elapsed, 'cost': cost, 'runtime_gold_access': 'none'})

    def attempt(item):
        p = result / f"{item['id']}.json"
        if p.exists() and json.loads(p.read_text()).get('status') == 'success':
            return None
        try:
            one(item)
            return None
        except Exception as e:  # noqa: BLE001
            import traceback
            atomic(out / 'failed' / f"{item['id']}.json", {'id': item['id'], 'error': repr(e), 'traceback': traceback.format_exc()})
            return item['id']

    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            failed = [x for x in pool.map(attempt, items) if x]
        manifest['failed_ids'] = failed
        if failed:
            raise RuntimeError(f'{len(failed)} items failed')
        done = [json.loads(p.read_text()) for p in result.glob('*.json')]
        assert len(done) == n and {d['id'] for d in done} == {x['id'] for x in items}
        assert meter.unattributed_calls == 0, 'metered requests outside any question context'
        manifest.update(status='complete', completed=n, cost_totals=cost_meter.summarize([d['cost'] for d in done]),
                        startup_unattributed_calls=startup_unattributed)
        atomic(out / 'closed.json', {'status': 'closed', 'requested': n, 'completed': n, 'runtime_gold_access': 'none'})
    except Exception as e:  # noqa: BLE001
        manifest.update(status='failed', error=repr(e))
        raise
    finally:
        manifest['ended'] = time.time()
        atomic(out / 'run-manifest.json', manifest)


if __name__ == '__main__':
    main()
