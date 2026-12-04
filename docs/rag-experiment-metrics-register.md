# PropRAG experiment metrics register

Generated runtime artifacts remain untracked under `experiment/experiment_results/`; this register records their immutable locations and audit status.

| Time (UTC) | Experiment | Stage | Requested/completed | Metric summary | Run directory | Commit/config | Status |
|---|---|---:|---:|---|---|---|---|
| 2026-10-10T00:00:00Z | proprag-main-2026-10-10 | smoke-1 | 1/1 | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/smoke-1/hotpotqa/offline-metrics.json` | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/smoke-1/hotpotqa` | `725192f`; HotpotQA canonical item 1; sealed PropRAG/bge-m3 index; Qwen3.5-9B-AWQ-4bit local endpoint | passed wiring / diagnostic metrics only |
| 2026-10-10T00:00:00Z | proprag-main-2026-10-10-concurrent-C1 | smoke-1 | 1/1 | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-1/hotpotqa/offline-metrics.json` | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-1/hotpotqa` | `e7a2c11`; worker-local beam-search state; `workers=5`; canonical item 1 | passed wiring / diagnostic metrics only |
| 2026-10-10T00:00:00Z | proprag-main-2026-10-10-concurrent-C1 | smoke-10 | 10/10 | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-10/hotpotqa/offline-metrics.json` | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-10/hotpotqa` | `e7a2c11`; worker-local beam-search state; `workers=5`; canonical items 1–10 | passed |
| 2026-10-10T00:00:00Z | proprag-main-2026-10-10-concurrent-C1 | smoke-100 | 100/100 | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-100/hotpotqa/offline-metrics.json` | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/concurrent-C1-f9b6ff6/smoke-100/hotpotqa` | `e7a2c11`; worker-local beam-search state; `workers=5`; canonical items 1–100 | passed; awaiting full-run approval |
| 2026-12-04T03:30:41Z | embedding-reuse-c5-causal | smoke-1 | 0/1 (hotpotqa, two_wiki), 1/1 (musique) | N/A (failed wiring check) | `/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-PropRAG/experiment/experiment_results/embedding-reuse/833bd2e-20261204T032930Z` | `833bd2e`; over-strict bitwise float64 equality tripped on `6.99e-14` `igraph` `prpack` solver reduction jitter while `ranking` & `paths` matched 100% | failed (wiring assertion repaired before smoke-1 restart) |

## Smoke-1 audit

- Runtime input: Gold-blind `{id, question}` projection only; the result item has no answer/evidence/context Gold fields.
- Index: HotpotQA sealed-index fingerprint is recorded in `run-manifest.json`; all sealed files were previously SHA-256 validated.
- Accounting: 1 requested, 1 completed, 0 failed, one atomic item artifact.
- Mechanism: PropRAG emitted 10 retrieved passage keys, five beam paths, five linked entities, then produced one final-answer-only local QA response.
- Diagnostic output: EM 0.0; Token-F1 0.4; Recall@10 0.0; full-evidence@10 0.0; 1 QA call; 1,613 tokens; 1.20 s wall time.
- Gold was read only by the offline scorer after `closed.json` existed. Smoke-1 does not make a quality selection.

## Concurrent candidate C1 audit

- Candidate commit: `e7a2c11 Isolate PropRAG query state for concurrent workers`.
- Scope: a new `BeamSearchPathFinder` is allocated per query; its active/subgraph state, cache and parameters are worker-local. Shared sealed graph, embedding arrays, stores, and corpus/index mappings remain read-only and are loaded exactly once for the dataset. Dense query-result mutation on the shared RAG object was removed.
- Smoke-1: 1/1, one local QA call; Gold-free artifact; EM 0.0, F1 0.4, Recall@10 0.5, full evidence@10 0.0 (diagnostic only).
- Smoke-10: 10/10 unique canonical IDs, no failed records and no Gold fields in any runtime artifact; each item emitted ten passages/five paths and one QA call. EM 0.7, Token-F1 0.9, Recall@10 0.9, full evidence@10 0.8; 19,050 tokens; summed per-item wall time 33.67 s.
- `run-manifest.json` records `workers=5` and one dataset-local shared read-only RAG/index topology. The canonical ordered-ID SHA-256 matches the supplied HotpotQA first-10 prefix.
- Smoke-100: 100/100 atomic success artifacts and unique canonical IDs; no runtime Gold fields; all items returned Top-10 passages and auditable token usage. EM 0.64, Token-F1 0.81325, Recall@10 0.90, full evidence@10 0.80; 100 local QA calls, 160,845 tokens, summed per-item time 356.88 s. This passed the accounting, Gold-isolation, artifact and fixed-prefix audit and requires user authorization before any full split run.
