# Embedding-Reuse C5: Strict Causal Replay on Per-Question Frozen Embedding Oracle

- **Rollback baseline:** `b2bd2f9` (`Update handoff with top-three protection results`)
- **Current quality champion:** `H0` (`aligned-main-v1`)
- **Candidate ID:** `C5`
- **Primary objective (cost endpoint, pre-registered separately from quality per Handoff Priority 3):**
  - Reduce per-question embedding API calls (`5 -> 3`, `-40%`) and total end-to-end input tokens (`embedding + reader LLM`) across all three datasets (`hotpotqa`, `two_wiki`, `musique`), with paired sign-flip permutation test `p < 0.05` after Holm-Bonferroni correction across the three datasets.
- **Mechanism invariant & quality non-regression guard:**
  - Within each question's isolated `ContextVar` scope, unique `bge-m3` embedding requests are resolved once from the live loopback service (`http://127.0.0.1:12001/v1`) into a question-local deterministic oracle (discarded immediately after that question completes; zero cross-question caching).
  - Both `control` (`QueryEmbeddingReuse(enabled=False)`) and `reuse` (`QueryEmbeddingReuse(enabled=True)`) execute `PropRAG.graph_search_with_proposition_entities` against the identical question-local deterministic oracle.
  - Required mechanism invariant: `100%` exact equality of `top-50 ranking`, `focused paths`, and `qa_context_keys[:K_q]` (with `igraph` `prpack` float64 PageRank reduction drift `< 1e-9`, typically `~1e-13`) between `control` and `reuse` on every question (`0` context changes, `EM` paired difference `0.00 pp`, paired 95% CI `[0.00, 0.00] >= -1.0 pp`).
  - Complete end-to-end reader execution is performed once per identical `qa_context_keys` (`Qwen3.5-9B-AWQ-4bit` @ `http://127.0.0.1:9999/v1`, `temperature=0`, `enable_thinking=False`) so all four mandatory metric groups (Answer EM/F1, Retrieval R@1/2/5/Match & AR@Match, End-to-End Resource calls/tokens/latency, and Protocol/Gold isolation) are audited.
- **Gate plan:** `smoke-1` startup verification -> `smoke-100` across `hotpotqa`, `two_wiki`, `musique` (`--workers=10`, sequential dataset processes, one shared read-only sealed index per process). No `full` run without explicit post-`smoke-100` human approval.
