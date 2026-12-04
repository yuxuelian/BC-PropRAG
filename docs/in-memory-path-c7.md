# In-Memory Path Scoring C7: Eliminating Stage-2 Concatenate Re-Embedding (`second_stage_filter_k=0` + `QueryEmbeddingReuse`)

- **Rollback baseline:** `d09b903` (`Record C6 entity-safe path compaction rejection and pivot to retrieval`)
- **Current quality champion:** `H0` (`aligned-main-v1`)
- **Candidate ID:** `C7`
- **Structural diagnosis:**
  - In `H0` (`aligned-main-v1`), `96.7%–97.5%` of all embedding tokens (`~2,148–2,412` tokens/question, representing `~60%` of total end-to-end model tokens) come from two Stage-2 HTTP `embeddings.create` calls (`second_stage_filter_k=40` at `depth=2` and `depth=3`) that re-encode up to 80 concatenated multi-hop proposition strings per question, even though every single proposition's normalized `bge-m3` vector is already resident in memory (`self.proposition_embeddings`).
- **Hypothesis & scoped mechanism (Cost & Latency Track):**
  - Keep `PropRAG`'s full two-stage retrieval, `focus_top_k=50` induced subgraph, `beam_width=4`, `max_path_length=3`, `K_q` context budget, and `Qwen3.5-9B-AWQ-4bit` reader prompt unchanged; enable request-local `QueryEmbeddingReuse` and set `second_stage_filter_k=0` so multi-hop paths in Stage 2 are scored directly in memory via normalized `average` proposition embeddings.
  - Expected mechanism effect: per-question embedding HTTP calls drop `5 -> 1` (`-80%`), embedding tokens drop `~99%` (`~2,360 -> ~23`), and total end-to-end model tokens (`embedding + reader LLM`) drop `~58%–67%`.
- **Pre-registered endpoints (`smoke-100` across `hotpotqa`, `two_wiki`, `musique`, compared to frozen `H0` `aligned-main-v1`):**
  - Primary cost endpoint: paired end-to-end total tokens (`embedding + reader LLM`) and embedding calls decrease on all three datasets with Holm-adjusted sign-flip `p < 0.05`.
  - Quality non-inferiority guards: paired 95% bootstrap CI lower bound `>= -1.0 pp` on both `EM` and `R@Match` across all three datasets. No `full` run without explicit post-`smoke-100` human approval.
