#!/usr/bin/env python3
"""Build one sealed, dataset-local seed=43 PropRAG index from archive-seed43-v1 OpenIE.

Never reads questions or Gold annotations. Reuses the sealed seed=43 Qwen3.5-9B
OpenIE entities/triples from BG-HippoRAG2-code/experiment/sder-rag/shared/archive-seed43-v1
and converts triples into proposition units with zero LLM extraction calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/shared/archive-seed43-v1'
TARGET_ROOT = ROOT / 'experiment/shared/02_indexs_seed43'
DATASETS = ('hotpotqa', 'musique', 'two_wiki')

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_bg_proprag_index import atomic_json, build_openie, sha256  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    args = parser.parse_args()

    dataset = args.dataset
    target = TARGET_ROOT / dataset
    sealed = target / 'SEALED.json'
    if sealed.exists():
        print(json.dumps({'dataset': dataset, 'status': 'already_sealed', 'index': str(target)}))
        return
    target.mkdir(parents=True, exist_ok=True)

    source_root = SOURCE_ROOT / dataset
    source_seal = json.loads((source_root / 'SEALED.json').read_text(encoding='utf-8'))
    if source_seal.get('dataset') != dataset:
        raise SystemExit('source dataset mismatch')
    native = Path(source_seal['native_index_manifest'])
    source_openie = source_root / native.parent / 'openie_state.json'
    inventory = {x['path']: x['sha256'] for x in source_seal['files']}
    for rel in (str(native), str(native.parent / 'openie_state.json')):
        p = source_root / rel
        if not p.is_file() or p.is_symlink() or sha256(p) != inventory[rel]:
            raise SystemExit(f'invalid source inventory: {rel}')
    source_manifest = json.loads((source_root / native).read_text(encoding='utf-8'))
    identity = source_manifest['openie']['identity']
    if identity['model_name'] != 'Qwen3.5-9B-AWQ-4bit':
        raise SystemExit(f'unexpected OpenIE producer: {identity["model_name"]}')
    payload = json.loads(source_openie.read_text(encoding='utf-8'))
    if payload['provenance']['identity'] != identity:
        raise SystemExit('OpenIE provenance mismatch')
    source_docs = payload['docs']
    corpus = [d['passage'] for d in source_docs]
    if len(corpus) != len(set(corpus)):
        raise SystemExit('duplicate passages in source OpenIE')

    source_binding = {
        'schema': 'bg-openie-source-seed43-v1',
        'split': 'seed43',
        'dataset': dataset,
        'model': identity['model_name'],
        'identity': identity,
        'source_seal': str(source_root / 'SEALED.json'),
        'source_seal_sha256': sha256(source_root / 'SEALED.json'),
        'source_manifest_sha256': sha256(source_root / native),
        'source_openie': str(source_openie),
        'source_openie_sha256': sha256(source_openie),
        'passages': len(corpus),
        'extraction_calls': 0,
    }
    atomic_json(target / 'source_binding.json', source_binding)
    openie_docs, stats = build_openie(corpus, source_docs)
    generated_openie = target / 'openie_results_prop_rag_shared.json'
    atomic_json(generated_openie, {'docs': openie_docs, 'source': str(source_openie)})

    from qwen_source import install_batched_stores

    sys.path.insert(0, str(ROOT))
    from src.proprag.PropRAG import PropRAG
    from src.proprag.utils.config_utils import BaseConfig

    work = target / 'Qwen3.5-9B-AWQ-4bit_bge-m3'
    os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
    config = BaseConfig(
        save_dir=str(target),
        dataset=None,
        llm_name='Qwen3.5-9B-AWQ-4bit',
        llm_base_url='http://127.0.0.1:9999/v1',
        embedding_model_name='bge-m3',
        embedding_base_url='http://127.0.0.1:12001/v1',
        embedding_api_key='EMPTY',
        embedding_dim=1024,
        embedding_batch_size=64,
        embedding_return_as_normalized=True,
        synonymy_edge_topk=16,
        synonymy_edge_sim_threshold=0.8,
        synonymy_edge_query_batch_size=512,
        synonymy_edge_key_batch_size=4096,
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
        save_openie=False,
        use_propositions=True,
    )
    config.api_key = 'EMPTY'
    rag = PropRAG(global_config=config)
    if Path(rag.working_dir) != work:
        raise RuntimeError(f'unexpected index work directory: {rag.working_dir}')
    rag.openie_results_path = str(generated_openie)
    install_batched_stores(rag)

    def forbid_extraction(*_args, **_kwargs):
        raise RuntimeError('unexpected OpenIE call: converted seed43 source must cover all passages')

    rag.openie.batch_openie = forbid_extraction
    rag.index(corpus)

    manifest = {
        'schema_version': 1,
        'rag_type': 'proprag',
        'split': 'seed43',
        'dataset': dataset,
        'sealed': False,
        'runtime_gold_access': 'none',
        'corpus': str(source_openie),
        'corpus_sha256': sha256(source_openie),
        'source_openie': str(source_openie),
        'source_openie_sha256': sha256(source_openie),
        'generated_openie': str(generated_openie),
        'generated_openie_sha256': sha256(generated_openie),
        'index_root': str(work),
        'embedding': {'model': 'bge-m3', 'endpoint': 'http://127.0.0.1:12001/v1', 'dimension': 1024, 'normalized': True},
        'graph': {
            'synonymy_edge_topk': 16,
            'synonymy_edge_sim_threshold': 0.8,
            'beam_width': 4,
            'max_path_length': 3,
            'second_stage_filter_k': 40,
        },
        'coverage': {'corpus_passages': len(corpus), **stats},
        'source_binding': source_binding,
    }
    atomic_json(target / 'index_build_report.json', manifest)
    native_graph = work / 'graph_0.8.graphml'
    required = [
        native_graph,
        work / 'chunk_embeddings/vdb_chunk.parquet',
        work / 'entity_embeddings/vdb_entity.parquet',
        work / 'proposition_embeddings/vdb_proposition.parquet',
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError(f'index build incomplete: {missing}')
    seal = {
        'schema_version': 1,
        'split': 'seed43',
        'dataset': dataset,
        'sealed': True,
        'index_root': str(work.relative_to(target)),
        'build_report_sha256': sha256(target / 'index_build_report.json'),
        'files': {str(p.relative_to(target)): sha256(p) for p in required + [generated_openie]},
    }
    atomic_json(sealed, seal)
    for p in sorted(target.rglob('*'), key=lambda x: len(x.parts), reverse=True):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    target.chmod(0o555)
    print(json.dumps({'dataset': dataset, 'status': 'sealed', 'index': str(target), 'coverage': manifest['coverage']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
