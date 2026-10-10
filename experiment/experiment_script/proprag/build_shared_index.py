#!/usr/bin/env python3
"""Build one sealed, dataset-local PropRAG index from shared corpus/OpenIE inputs.

The builder never reads questions or Gold annotations.  It reuses the matching
DCF-RAG OpenIE entities/triples and converts triples into proposition units;
passages absent from that source receive a deterministic title proposition so
corpus coverage remains complete without an extraction-model call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ("hotpotqa", "musique", "two_wiki")
SOURCE_NAMES = {"hotpotqa": "hotpotqa", "musique": "musique", "two_wiki": "two_wiki"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def normalize_triple(triple: object) -> tuple[str, list[str]] | None:
    if not isinstance(triple, (list, tuple)) or len(triple) < 3:
        return None
    subject, relation, obj = (str(x).strip() for x in triple[:3])
    if not subject or not relation or not obj:
        return None
    return f"{subject} {relation} {obj}.", list(dict.fromkeys((subject, obj)))


def build_openie(corpus: list[str], source_docs: list[dict]) -> tuple[list[dict], dict]:
    source_by_passage = {str(row.get("passage")): row for row in source_docs if row.get("passage")}
    records: list[dict] = []
    reused = fallback = triple_count = 0
    for passage in corpus:
        source = source_by_passage.get(passage)
        entities = list(dict.fromkeys(str(x).strip() for x in (source or {}).get("extracted_entities", []) if str(x).strip()))
        propositions = []
        for triple in (source or {}).get("extracted_triples", []):
            normalized = normalize_triple(triple)
            if normalized is None:
                continue
            text, triple_entities = normalized
            propositions.append({"text": text, "entities": triple_entities})
        if source is not None:
            reused += 1
        if not propositions:
            title = passage.split("\n", 1)[0].strip() or passage[:160]
            propositions = [{"text": f"{title} is described in the indexed passage.", "entities": [title]}]
            fallback += 1
        if not entities:
            entities = list(dict.fromkeys(entity for prop in propositions for entity in prop["entities"]))
        triple_count += len(propositions)
        records.append({"passage": passage, "extracted_entities": entities, "extracted_triples": [], "propositions": propositions})
    return records, {"source_openie_reused_passages": reused, "fallback_proposition_passages": fallback, "propositions": triple_count}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--force", action="store_true", help="replace an existing unsealed index only")
    args = parser.parse_args()

    dataset = args.dataset
    target = ROOT / "experiment/shared/02_indexs" / dataset
    sealed = target / "SEALED.json"
    if sealed.exists():
        raise SystemExit(f"sealed index exists and is immutable: {sealed}")
    if target.exists() and any(target.iterdir()):
        if not args.force:
            raise SystemExit(f"index directory is nonempty: {target}; use --force only before sealing")
        shutil.rmtree(target)
    target.mkdir(parents=True)

    corpus_path = ROOT / "experiment/shared/01_corpora" / dataset / "corpus.jsonl"
    source_index = ROOT / "/home/kaibo/DCF-RAG/DCF-RAG/experiment/shared/02_indexs"
    # Path above is absolute by intent; keep it explicit in the provenance report.
    source_index = Path("/home/kaibo/DCF-RAG/DCF-RAG/experiment/shared/02_indexs")
    source_openie = next((source_index / dataset).glob("openie_results_ner_*.json"))
    corpus = [row["content"] for row in json_rows(corpus_path)]
    source_docs = json.loads(source_openie.read_text(encoding="utf-8")).get("docs", [])
    openie_docs, stats = build_openie(corpus, source_docs)
    generated_openie = target / "openie_results_prop_rag_shared.json"
    atomic_json(generated_openie, {"docs": openie_docs, "source": str(source_openie)})

    import sys
    sys.path.insert(0, str(ROOT))
    from src.proprag.PropRAG import PropRAG
    from src.proprag.utils.config_utils import BaseConfig

    work = target / "Qwen3.5-9B-AWQ-4bit_bge-m3"
    config = BaseConfig(
        save_dir=str(target), dataset=None, llm_name="Qwen3.5-9B-AWQ-4bit", llm_base_url="http://127.0.0.1:9999/v1",
        embedding_model_name="bge-m3", embedding_base_url="http://127.0.0.1:12001/v1", embedding_api_key="EMPTY", embedding_dim=1024,
        embedding_batch_size=64, embedding_return_as_normalized=True, synonymy_edge_topk=16, synonymy_edge_sim_threshold=0.8,
        synonymy_edge_query_batch_size=512, synonymy_edge_key_batch_size=4096, force_index_from_scratch=True,
        force_openie_from_scratch=False, save_openie=False, use_propositions=True,
    )
    # BaseConfig reads the repository's optional OpenRouter key file during
    # initialization.  This run targets a local OpenAI-compatible endpoint,
    # which requires only a non-empty placeholder credential.
    config.api_key = "EMPTY"
    rag = PropRAG(global_config=config)
    if Path(rag.working_dir) != work:
        raise RuntimeError(f"unexpected index work directory: {rag.working_dir}")
    rag.openie_results_path = str(generated_openie)
    rag.index(corpus)

    manifest = {
        "schema_version": 1, "rag_type": "proprag", "dataset": dataset, "sealed": False,
        "runtime_gold_access": "none", "corpus": str(corpus_path), "corpus_sha256": sha256(corpus_path),
        "source_openie": str(source_openie), "source_openie_sha256": sha256(source_openie),
        "generated_openie": str(generated_openie), "generated_openie_sha256": sha256(generated_openie),
        "index_root": str(work), "embedding": {"model": "bge-m3", "endpoint": "http://127.0.0.1:12001/v1", "dimension": 1024, "normalized": True},
        "graph": {"synonymy_edge_topk": 16, "synonymy_edge_sim_threshold": 0.8, "beam_width": 4, "max_path_length": 3, "second_stage_filter_k": 40},
        "coverage": {"corpus_passages": len(corpus), **stats},
    }
    atomic_json(target / "index_build_report.json", manifest)
    native = work / "graph_0.8.graphml"
    required = [native, work / "chunk_embeddings/vdb_chunk.parquet", work / "entity_embeddings/vdb_entity.parquet", work / "proposition_embeddings/vdb_proposition.parquet"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"index build incomplete: {missing}")
    seal = {"schema_version": 1, "dataset": dataset, "sealed": True, "index_root": str(work.relative_to(target)), "build_report_sha256": sha256(target / "index_build_report.json"), "files": {str(path.relative_to(target)): sha256(path) for path in required + [generated_openie]}}
    atomic_json(sealed, seal)
    print(json.dumps({"dataset": dataset, "index": str(target), "coverage": manifest["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
