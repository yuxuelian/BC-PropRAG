"""Compare request-local embedding reuse on identical live PropRAG retrievals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import hashlib
import json
import time
from pathlib import Path

from query_embedding_reuse import QueryEmbeddingReuse
from runner_support import ROOT, DATASETS, atomic, load_rag, runtime_items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('output', type=Path)
    p.add_argument('--stage', choices=('smoke-1', 'smoke-100'), required=True)
    p.add_argument('--workers', default=10, type=int)
    args = p.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'experiment/experiment_results/embedding-reuse') or args.workers != 10:
        p.error('invalid output owner or workers')
    items = runtime_items(args.dataset, 1 if args.stage == 'smoke-1' else 100)
    rag = load_rag(args.dataset)
    model = rag.embedding_model
    events = ContextVar('embedding_events')
    create = model.client.embeddings.create

    def metered(**kwargs):
        result = create(**kwargs)
        if result.model != 'bge-m3' or result.usage is None:
            raise ValueError('unexpected embedding model or missing usage')
        events.get().append(result.usage.prompt_tokens)
        return result

    model.client.embeddings.create = metered
    reuse = QueryEmbeddingReuse(model.batch_encode)
    model.batch_encode = reuse
    out.mkdir(parents=True)
    manifest = dict(dataset=args.dataset, stage=args.stage, workers=args.workers,
                    ids=[x['id'] for x in items], scope='live retrieval only', status='running')
    atomic(out / 'run-manifest.json', manifest)

    def one(entry):
        i, item = entry
        question = item['question']
        record = {'id': item['id'], 'status': 'success'}
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            counts = []
            token = events.set(counts)
            try:
                start = time.monotonic()
                with reuse.query(question, enabled=enabled):
                    ids, scores, paths, *_ = rag.graph_search_with_proposition_entities(
                        question, link_top_k=rag.global_config.linking_top_k,
                        passage_node_weight=rag.global_config.passage_node_weight,
                        two_stage_processing=True, focus_top_k=50)
                elapsed = time.monotonic() - start
            finally:
                events.reset(token)
            record['reuse' if enabled else 'control'] = dict(
                ranking=[int(x) for x in ids[:50]], scores=[float(x) for x in scores[:50]],
                paths=paths, calls=len(counts), tokens=sum(counts), seconds=elapsed)
        name = hashlib.sha256(item['id'].encode()).hexdigest() + '.json'
        atomic(out / 'items' / name, record)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, enumerate(items)))
        manifest['status'] = 'success'
    except Exception:
        manifest['status'] = 'failed'
        raise
    finally:
        atomic(out / 'run-manifest.json', manifest)


if __name__ == '__main__':
    main()
