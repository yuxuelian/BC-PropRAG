# Retrieval-Specificity C7: Inverse-Document-Frequency Entity Weighting in PropRAG PPR

- **Rollback baseline:** `d09b903` (`Record C6 entity-safe path compaction rejection and pivot to retrieval`)
- **Current quality champion:** `H0` (`aligned-main-v1`)
- **Candidate ID:** `C7`
- **Hypothesis:**
  - `PropRAG.graph_search_with_proposition_entities` currently assigns a uniform `1.0` reset weight to the top-40 Stage-1 entities (ignoring both proposition similarity and entity corpus frequency) and unnormalized `max(scores)` to the top-5 Stage-2 entities (ignoring `ent_node_to_num_chunk` computed during indexing).
  - Weighting each entity reset seed by `score / ent_doc_freq[entity_key]` (where `ent_doc_freq` is the number of corpus chunks mentioning that entity in `openie_info`, zero Gold access) down-weights hub entities and improves `R@5`, `R@Match`, `AR@Match`, and downstream `EM`/`F1`, while retaining `C5`'s lossless `QueryEmbeddingReuse` (`5 -> 3` embedding calls).
- **Constant configuration:**
  - Sealed `experiment/shared/02_indexs/{dataset}`, `bge-m3` @ `127.0.0.1:12001/v1`, `Qwen3.5-9B-AWQ-4bit` @ `127.0.0.1:9999/v1` (`temperature=0`, `max_tokens=4000`, `enable_thinking=False`), `K_q` from `aligned-main-v1`, `beam_width=4`, `max_path_length=3`, `second_stage_filter_k=40`, `focus_top_k=50`, `passage_node_weight=0.05`.
- **Gate plan (per `rag-experiment-protocol` Section 3.1):**
  - Ablation scope: `hotpotqa` `smoke-1` -> `smoke-100` (`--workers=10`). If `hotpotqa` `smoke-100` improves retrieval/answer quality over `H0`, expand to `two_wiki` and `musique` `smoke-100` for cross-dataset validation. No `full` run without explicit post-`smoke-100` human approval.
