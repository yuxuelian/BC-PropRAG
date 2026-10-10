# PropRAG experiment metrics register

Generated runtime artifacts remain untracked under `experiment/experiment_results/`; this register records their immutable locations and audit status.

| Time (UTC) | Experiment | Stage | Requested/completed | Metric summary | Run directory | Commit/config | Status |
|---|---|---:|---:|---|---|---|---|
| 2026-10-10T00:00:00Z | proprag-main-2026-10-10 | smoke-1 | 1/1 | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/smoke-1/hotpotqa/offline-metrics.json` | `/home/kaibo/PropRAG/experiment/experiment_results/proprag-main-2026-10-10/smoke-1/hotpotqa` | `725192f`; HotpotQA canonical item 1; sealed PropRAG/bge-m3 index; Qwen3.5-9B-AWQ-4bit local endpoint | passed wiring / diagnostic metrics only |

## Smoke-1 audit

- Runtime input: Gold-blind `{id, question}` projection only; the result item has no answer/evidence/context Gold fields.
- Index: HotpotQA sealed-index fingerprint is recorded in `run-manifest.json`; all sealed files were previously SHA-256 validated.
- Accounting: 1 requested, 1 completed, 0 failed, one atomic item artifact.
- Mechanism: PropRAG emitted 10 retrieved passage keys, five beam paths, five linked entities, then produced one final-answer-only local QA response.
- Diagnostic output: EM 0.0; Token-F1 0.4; Recall@10 0.0; full-evidence@10 0.0; 1 QA call; 1,613 tokens; 1.20 s wall time.
- Gold was read only by the offline scorer after `closed.json` existed. Smoke-1 does not make a quality selection.
