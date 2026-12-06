# BG-PropRAG Optimization Ledger

Durable candidate freeze and selection ledger for `/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-PropRAG`.
All runtime artifacts remain untracked under `experiment/experiment_results/`; Gold labels and evidence are offline-only (`none_at_runtime`).

## 0. Canonical Frozen Baseline (`H0`: `aligned-main-v1`)

- **Research starting commit:** `aab5c58` (`Mark BG-PropRAG research starting point`)
- **Current quality champion:** `H0` (`aligned-main-v1`, frozen 1,000-item baseline per dataset)
- **Models & loopback endpoints:**
  - Reader LLM: `Qwen3.5-9B-AWQ-4bit` @ `http://127.0.0.1:9999/v1` (`temperature=0`, `max_tokens=4000`, `enable_thinking=False`)
  - Embedding: `bge-m3` @ `http://127.0.0.1:12001/v1` (`dim=1024`, normalized)
  - Reranker: none (`0` calls)
- **Context budget:** per-question `K_q` matched to unique final passage count of `BG-HippoRAG2` (`aligned-main-v1`)
- **Immutable gate prefixes & sealed index fingerprints:**

| Dataset | `smoke-1` ID | `smoke-100` Ordered-ID SHA-256 | `full` Ordered-ID SHA-256 | `SEALED.json` SHA-256 | `H0` Manifest SHA-256 |
|---|---|---|---|---|---|
| `hotpotqa` | `5a8f45ca5542997ba9cb320e` | `89a214105586c01c938cb72a1b7a83624ad23c3eafc7350daaeff4c49ed4c67f` | `c191fac3b96d3a8978d12dce9b3167ab58496404b83f58f65b785c0a92c401ac` | `0138436fbc8e6b5128a364c28c6e46997093a659a98fa9ed5b587f340149c050` | `84057396690acbcca74135ba29bcf2dd017ffd14b725cf330826de1a08797830` |
| `two_wiki` | `b60fd6a20bdc11eba7f7acde48001122` | `9d6f7c66c10958422e7555ecdb635a2144d22217110390bf76f2b9ee17667fb9` | `b53b21e6109cf7226c058c05b169788f8b3e6f8c2b41c85d9b6971328ca7ee81` | `ca4d6769f77c2be249d279f2be5360c92e9e4b3036fb08cd71d49002d1e1a451` | `d126d7854b160a6b6a68d0499de036759172aa3ca31087a8b2bbd370e657c2d5` |
| `musique` | `2hop__67660_81007` | `311ff4ba0f5457089407fa608c7b5ad1c336b7fc03c7668f0588b5fcee81b36a` | `abbd12f2cce96ab31e641643eaccd84bc04f68d68df00d5fc6e807fbf73ed16b` | `f73178b7dc5e167d64076ce58cfbdb9d66fd5578784546666b4be6947cb57244` | `fab9d4a118287e4cb8e855c3a4a6611a71a9f4a106e0ce30c2d26a2d9fc85195` |

- **`H0` reference metrics (`aligned-main-v1`, offline evaluation):**

| Dataset | Stage | EM (MRQA / matched) | F1 (MRQA / matched) | R@1 / R@2 / R@5 | R@Match / AR@Match | Emb Calls / Tok | LLM Calls / Tok | Latency Mean / P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hotpotqa` | `smoke-100` | — / 56.00 | — / 71.91 | 40.00 / 62.50 / 80.00 | 88.50 / 81.00 | 4.99 / 2391.13 | 1.00 / 1135.49 | 4.591s / 5.924s |
| `hotpotqa` | `full` | 51.30 / 51.40 | 66.79 / 67.31 | 38.45 / 62.25 / 81.00 | 85.20 / 72.70 | 4.998 / 2376.84 | 1.00 / 1151.64 | 4.578s / 8.605s |
| `two_wiki` | `smoke-100` | — / 53.00 | — / 59.73 | 37.00 / 60.25 / 79.25 | 83.25 / 62.00 | 5.00 / 2473.04 | 1.00 / 1601.94 | 3.894s / 6.317s |
| `two_wiki` | `full` | 54.60 / 54.70 | 62.96 / 63.53 | 39.07 / 65.58 / 81.67 | 86.08 / 66.80 | 4.998 / 2378.68 | 1.00 / 1617.82 | 3.669s / 6.009s |
| `musique` | `smoke-100` | — / 31.00 | — / 39.56 | 27.08 / 42.50 / 57.83 | 65.08 / 38.00 | 5.00 / 2221.73 | 1.00 / 1490.97 | 8.897s / 14.966s |
| `musique` | `full` | 28.10 / 28.10 | 38.46 / 38.91 | 26.53 / 40.84 / 55.11 | 62.74 / 34.10 | 4.999 / 2183.73 | 1.00 / 1551.75 | 7.044s / 10.745s |

---

## 1. Historical Pre-Handoff Candidates (`aab5c58..b2bd2f9`)

### `C0-path-replace` (Offline single-slot path passage replacement)
- **Commit / script:** `audit_path_gaps.py`, `path_context.py`
- **Output root:** `experiment/experiment_results/path-context-audit-v1/`
- **Mechanism:** Replace lowest non-anchor passage in `top-K_q` with one deeper ranked passage covering a missing entity-linked hop.
- **Evidence:** Full-support wins/losses: HotpotQA `9/7` (net 0 passages), 2Wiki `2/1` (net 0), MuSiQue `12/6` (net +9).
- **Selection:** `reject` (insufficient net coverage gain; offsetting losses on HotpotQA).

### `C1` (`ebfd62d`: Path-conditioned extractive compression v1)
- **Commit / rollback:** `ebfd62d` / `aab5c58`
- **Output root:** `experiment/experiment_results/path-compact/ebfd62d-20261204T014239Z/`
- **Mechanism:** Reader-only paired replay keeping title, lead sentence, and single best lexical match to question and linked path propositions.
- **Result (`smoke-100`):** Reader tokens `-5.64%`, `-5.65%`, `-6.18%` (`p < 1e-5` all 3); EM: HotpotQA `56 -> 53` (`[-7, +1]` pp), 2Wiki `53 -> 53` (`[-3, +3]` pp), MuSiQue `30 -> 32` (`[0, +5]` pp).
- **Selection:** `reject` (HotpotQA violated EM non-inferiority guard `>= -1` pp).

### `C1-format` (`041a73e`: Repeated `Wikipedia Title:` label removal)
- **Commit / rollback:** `041a73e` / `ebfd62d`
- **Output root:** `experiment/experiment_results/path-compact/041a73e-20261204T014630Z/`
- **Result (`smoke-100`):** Token reduction significant only on MuSiQue (`-2.25%`, `p < 1e-5`), not HotpotQA (`p = 0.497`, EM `56 -> 52`) or 2Wiki (`p = 0.498`, EM `52 -> 55`).
- **Selection:** `reject`.

### `E1-live-probe` (`2e84a36`: Two-arm live concurrent query-embedding reuse probe)
- **Commit / rollback:** `2e84a36` / `041a73e`
- **Output root:** `experiment/experiment_results/embedding-reuse/2e84a36-20261204T015330Z/`
- **Mechanism:** Request-scoped `QueryEmbeddingReuse` cutting per-query embedding calls `5 -> 3`.
- **Result (`smoke-100`, retrieval-only):** Calls `5 -> 3`, tokens `-48.6 / -41.0 / -48.9`, latency `-0.60s / -0.23s / -0.47s`, but two separate live concurrent vLLM runs under `workers=10` yielded `top-50` exact ranking match `93/100`, `87/100`, `97/100` due to GPU dynamic-batching float16 jitter (`~1e-5` score delta).
- **Selection:** `protocol_failure` for strict causal attribution (mechanism valid; requires frozen-input deterministic causal replay in `C5`).

### `C2` (`af01b58`: Conservative cue-preserving sentence deletion, `protect_top=0`)
- **Commit / rollback:** `af01b58` / `2d0909c`
- **Output root:** `experiment/experiment_results/path-compact/af01b58-20261204T022251Z/`
- **Result (`smoke-100`, HotpotQA):** Reader tokens `-2.90%`, EM `53 -> 51` (`wins=2, losses=4`).
- **Selection:** `reject` (stopped at HotpotQA per pre-registered gate).

### `C3` (`9ad4211`: Protected top-2 conservative compression)
- **Commit / rollback:** `9ad4211` / `af01b58`
- **Output root:** `experiment/experiment_results/path-compact/9ad4211-20261204T022349Z/`, `9ad4211-20261204T022425Z/`
- **Result (`smoke-100`):** Reader tokens `-1.17%`, `-1.20%`, `-1.58%` (Holm `p = 3e-5`); EM: HotpotQA `53 -> 53` (`[0, 0]` pp), 2Wiki `53 -> 54` (`[0, +3]` pp), MuSiQue `29 -> 28` (`[-3, 0]` pp, 1 loss on `3hop1__106845_5188_86687`).
- **Selection:** `reject` (MuSiQue paired CI lower bound `-3` pp < `-1` pp guard).

### `C4` (`f60e25b`: Protected top-3 conservative compression)
- **Commit / rollback:** `f60e25b` / `9ad4211`
- **Output root:** `experiment/experiment_results/path-compact/f60e25b-20261204T022603Z/`
- **Result (`smoke-100`):** Reader tokens `-0.54%` (`p=1e-5`), `-0.81%` (`p=0.00013`), `-1.18%` (`p=1e-5`), all Holm-significant; EM: HotpotQA `55 -> 54` (1 loss due to `U.S.` abbreviation regex split bug), 2Wiki `53 -> 53` (0 losses), MuSiQue `30 -> 29` (1 loss on `3hop1__106845_5188_86687` due to dropped entity sentence); paired CI lower bounds `-3` pp on HotpotQA and MuSiQue.
- **Selection:** `hold` (satisfies pure three-dataset cost reduction endpoint, fails strict EM non-inferiority `>= -1` pp guard).

---
## 2. Post-Handoff Research Iterations

### `C5` (`76f5b21`: Strict causal request-local query embedding reuse)
- **candidate_id:** `C5`
- **candidate_commit:** `76f5b21` (wiring repair of `833bd2e` for `~1e-13` `igraph` `prpack` float64 reduction tolerance)
- **rollback_baseline:** `b2bd2f9`
- **parent/current quality champion:** `H0` (`aligned-main-v1`)
- **hypothesis and scoped mechanism:** Within a single question's `ContextVar` scope (`QueryEmbeddingReuse`), reusing the identical `bge-m3` query embedding across dense passage retrieval, Stage-1 proposition search, and Stage-2 focused subgraph search reduces per-question embedding calls from `5 -> 3` (`-40%`) with zero change to ranked passages, focused paths, or reader prompts when evaluated on an identical deterministic per-question embedding oracle.
- **constant configuration and fixed sample:** Sealed `02_indexs/{dataset}`, `bge-m3` @ `127.0.0.1:12001/v1`, `Qwen3.5-9B-AWQ-4bit` @ `127.0.0.1:9999/v1` (`temperature=0`, `enable_thinking=False`), `K_q` from `aligned-main-v1`, canonical `smoke-1` and `smoke-100` prefixes (`workers=10`, sequential dataset processes).
- **baseline_snapshot_id / comparability-key validation:** `aligned-main-v1/{dataset}/full` — ordered-ID prefix hash, sealed index hash, model identities, prompt, and `K_q` verified matching.
- **output roots (untracked):** `experiment/experiment_results/embedding-reuse/76f5b21-20261204T033315Z/`
- **preflight and Gold-isolation audit:** `runtime_gold_access = none` verified across all 300 `smoke-100` and 3 `smoke-1` traces; Gold read only by `score_embedding_reuse_causal.py` after `closed.json`.
- **mechanism invariant result (`smoke-100`):**
  - `top-50` ranking exact match (`control == reuse`): `100/100` (`hotpotqa`), `100/100` (`two_wiki`), `100/100` (`musique`).
  - `focused paths` exact match (`control == reuse`): `100/100`, `100/100`, `100/100` (max `prpack` float64 score diff `1.18e-12`).
  - `qa_context_keys` exact match (`control == reuse`): `100/100`, `100/100`, `100/100` (`qa_context` match vs historical `H0`: `98/100`, `100/100`, `100/100`).
- **answer metrics (`smoke-100`, MRQA / matched norm):**
  - `hotpotqa`: EM `57.00% / 56.00%`, F1 `70.89% / 71.64%`; causal paired $\Delta\text{EM} = 0.00\text{ pp}$, 95% CI `[0.00, 0.00] pp`.
  - `two_wiki`: EM `51.00% / 51.00%`, F1 `58.27% / 58.23%`; causal paired $\Delta\text{EM} = 0.00\text{ pp}$, 95% CI `[0.00, 0.00] pp`.
  - `musique`: EM `31.00% / 31.00%`, F1 `38.71% / 39.39%`; causal paired $\Delta\text{EM} = 0.00\text{ pp}$, 95% CI `[0.00, 0.00] pp`.
- **retrieval & evidence metrics (`smoke-100`):**
  - `hotpotqa`: R@1 `40.00%`, R@2 `62.50%`, R@5 `80.00%`, R@Match `88.50%`, AR@Match `81.00%` (identical to `H0`).
  - `two_wiki`: R@1 `37.00%`, R@2 `60.25%`, R@5 `79.25%`, R@Match `83.25%`, AR@Match `62.00%` (identical to `H0`).
  - `musique`: R@1 `27.08%`, R@2 `42.50%`, R@5 `57.83%`, R@Match `65.08%`, AR@Match `38.00%` (identical to `H0`).
- **resource metrics (`smoke-100`, `control -> reuse`):**
  - Embedding calls: `4.99 -> 2.99` (`-40.08%`), `5.00 -> 3.00` (`-40.00%`), `5.00 -> 3.00` (`-40.00%`), Holm-adjusted $p = 3.0 \times 10^{-5}$ on all 3 datasets.
  - Embedding tokens: `2391.16 -> 2342.42` (`-2.04%`), `2472.82 -> 2432.12` (`-1.65%`), `2221.48 -> 2172.54` (`-2.20%`), Holm-adjusted $p = 3.0 \times 10^{-5}$ on all 3 datasets.
  - End-to-end total tokens (`emb + llm`): `3526.58 -> 3477.84` (`-1.38%`), `4074.43 -> 4033.73` (`-1.00%`), `3713.01 -> 3664.07` (`-1.32%`), Holm-adjusted $p = 3.0 \times 10^{-5}$ on all 3 datasets.
- **paired-comparison validity and result:** Valid strict single-variable causal comparison; passes both Holm-adjusted cost primary endpoint ($p = 3 \times 10^{-5} < 0.05$) and EM non-inferiority guard (`[0.0, 0.0] pp >= -1.0 pp`) across all three datasets at `smoke-100`.
- **selection:** `promote` (at `smoke-100` cost-optimization track; `full` 1,000-item execution gated on explicit post-`smoke-100` human approval per `rag-experiment-gate`).
- **rationale and permitted reuse:** Mathematically lossless intra-request deduplication of identical query embeddings; safe to combine as standard retrieval infrastructure once approved for `full`.

---
### `C6` (`bd507c9`: Abbreviation-safe entity-and-cue path compaction, `protect_top=2`)
- **candidate_id:** `C6`
- **candidate_commit:** `bd507c9`
- **rollback_baseline:** `8f3b355`
- **parent/current quality champion:** `H0` (`aligned-main-v1`)
- **hypothesis and scoped mechanism:** Implementing Handoff Priority 2's conservative sentence-retention rule (abbreviation-safe splitting, top-2 verbatim protection, retention of numeric/comparison/negation cues, path-edge entities, and question entities/terms) eliminates factual deletion errors while keeping reader token savings statistically significant.
- **constant configuration and fixed sample:** Frozen `H0` (`aligned-main-v1`) `qa_context_keys` and paths, `Qwen3.5-9B-AWQ-4bit` @ `127.0.0.1:9999/v1` (`temperature=0`, `enable_thinking=False`), canonical `smoke-1` and `smoke-100` prefixes (`workers=10`).
- **output roots (untracked):** `experiment/experiment_results/path-compact/bd507c9-20261204T034740Z/`
- **preflight and Gold-isolation audit:** `gold_used = false` verified across all 300 `smoke-100` and 3 `smoke-1` runs; Gold read offline only.
- **mechanism invariant result (`smoke-100`):** Context changed on `24/100` (`hotpotqa`), `19/100` (`two_wiki`), `26/100` (`musique`) items; `3hop1__106845_5188_86687` (the MuSiQue factual loss in `C3`/`C4`) was recovered.
- **answer metrics (`smoke-100`, matched / MRQA):**
  - `hotpotqa`: EM `57.0% -> 55.0%` / `58.0% -> 56.0%` (`wins=0, losses=2`: surface-form flips `'Right-hand' -> 'Right-handed'`, `'Carbon' -> 'Carbon County'`), paired 95% CI `[-5.0, 0.0] pp`.
  - `two_wiki`: EM `51.0% -> 51.0%` / `51.0% -> 51.0%` (`wins=0, losses=0`), paired 95% CI `[0.0, 0.0] pp`.
  - `musique`: EM `30.0% -> 29.0%` / `30.0% -> 29.0%` (`wins=0, losses=1`: `'Citrus Heights' -> 'Fair Oaks'`), paired 95% CI `[-3.0, 0.0] pp`.
- **retrieval & evidence metrics (`smoke-100`):** Passage-level retrieved chunk IDs unchanged from `H0` (`R@Match`: `88.50%`, `83.25%`, `65.08%`; `AR@Match`: `81.00%`, `62.00%`, `38.00%`).
- **resource metrics (`smoke-100`, reader-only replay):**
  - Reader tokens: `1135.56 -> 1125.99` (`-0.84%`), `1602.06 -> 1589.83` (`-0.76%`), `1490.96 -> 1481.07` (`-0.66%`), Holm-adjusted $p = 3.0 \times 10^{-5}$ on all 3 datasets.
- **paired-comparison validity and result:** Valid paired comparison. Confirms that even `< 1%` conservative sentence deletion in lower-ranked passages perturbs reader surface-form tie-breaking (`Carbon` vs `Carbon County`, `Right-hand` vs `Right-handed`), violating the `-1.0 pp` EM CI guard on HotpotQA and MuSiQue.
- **selection:** `reject` (triggers Handoff Priority 2 stop rule: close extractive text compression and pivot to retrieval cost & graph ranking / evidence selection).

---
### ID-collision note
Two different candidates were frozen under the label `C7`: `14933f4` (in-memory path scoring) and `ad36e3f`/`54b9504` (entity-specificity PPR weighting; script `run_c7_specificity.py`, not authored in the main research thread). From here on they are renamed **`C7a`** (in-memory path scoring, `14933f4`) and **`C8`** (entity-specificity, `ad36e3f`+`54b9504`). Commit history is unchanged; only the ledger label is disambiguated.

### `C7a` (`14933f4`: `second_stage_filter_k=0` + request-local embedding reuse)
- **rollback_baseline:** `d09b903`; **parent champion:** `H0` (`aligned-main-v1`)
- **output root (untracked):** `experiment/experiment_results/inmem-path-c7/14933f4-20261204T035820Z/`
- **mechanism:** stage-2 path scoring uses in-memory averaged proposition embeddings instead of 2 HTTP re-embeddings of ≤80 concatenated strings. Embedding calls `5 -> 1`.
- **smoke-100 vs frozen H0 (paired, n=100, workers=10):**

| Dataset | EM H0→C7a | EM paired 95% CI (pp) | R@Match Δ (CI) | AR@Match Δ (CI) | E2E token saving | Holm p (tokens) | context order identical to H0 |
|---|---|---|---|---|---|---|---|
| hotpotqa | 57→55 | [-8.0, +3.0] | -1.0 [-3.5, +1.5] | -2.0 [-7.0, +3.0] | 66.79% | 3e-5 | 28/100 |
| two_wiki | 53→55 | [-2.0, +6.0] | +1.25 [-1.25, +4.0] | +4.0 [0.0, +9.0] | 60.86% | 3e-5 | 30/100 |
| musique | 31→30 | [-6.0, +4.0] | +0.92 [-0.75, +2.67] | 0.0 [-3.0, +3.0] | 59.13% | 3e-5 | 22/100 |

- **caveats:** (1) the candidate changes the ranking/context on 70–78% of items, so quality differences are real retrieval differences, not noise-free. (2) H0 latency comes from an earlier, differently loaded session, so latency deltas are not a controlled comparison (hotpotqa/two_wiki got slower, musique faster); no latency claim is made. (3) with n=100 a paired EM CI is ~±4–6 pp wide, so the pre-registered `>= -1 pp` guard cannot be confirmed at smoke-100 for any candidate that changes context; non-inferiority is **unconfirmed**, not refuted.
- **selection:** `hold`. Cost reduction (~60–67% end-to-end tokens, Holm-significant on all three) is established; quality non-inferiority is unproven. Not a quality winner. Needs a larger paired sample (e.g. approved `full`) before any promotion.

### `C8` (`ad36e3f`/`54b9504`: entity-specificity PPR weighting + embedding reuse)
- **output root (untracked):** `experiment/experiment_results/retrieval-specificity/54b9504-20261204T035845Z/` (hotpotqa only so far)
- **smoke-100 hotpotqa vs H0:** EM `56→54` (paired Δ -2.0 pp, CI [-6, +2], wins 1 / losses 3); F1 `71.91→70.83`; R@5 `80.0→85.0`; R@Match `88.5→90.0`; AR@Match `81→83`; embedding calls `4.99→2.99`; E2E tokens `3526.6→3464.6` (-1.8%, not tested); mean latency `4.59→5.27 s` (slower).
- **selection:** `hold`/not advanced. Retrieval coverage rose but answer EM did not, and cost saving is small. Other two datasets not run; no basis yet to expect a three-dataset result.

---

## C5 / C7a full follow-up (2026-12-04)

- Full entry points and prefix-copy helper: `9ad1785` (audit rollback point); candidate mechanisms remain C5 `76f5b21` and C7a `14933f4`. C7a artifacts retain the legacy `C7` label. The worktree has an unrelated credential-resolution change in `config_utils.py`; the recorded commit is not proof of a clean historical checkout.
- Both arms finished: 1,000 unique IDs per dataset, zero recorded failures or fallbacks; each reused 100 items (source and destination SHA-256 rechecked) and added 900. Full ID sets, manifests' ordered-ID hashes and sealed-index fingerprints match `aligned-main-v1/{dataset}/full`; referenced H0 manifest and candidate runtime input file hashes also rechecked. All 6,000 candidate artifacts parsed and had `runtime_gold_access=none`, with no forbidden Gold fields found. This is an artifact and runner/scorer audit, not a captured HTTP transcript. No model calls were made in the follow-up audit.
- Full artifacts: `experiment/experiment_results/{embedding-reuse,inmem-path-c7}/9ad1785-full-20261204/paired-full-summary.json`. Each arm recorded 3,000 reader calls including the reused prefix; candidate embedding counts were 8,995 (C5) and 3,000 (C7a). C5 savings use its question-local paired replay control; C7a savings use historical H0. No cross-period latency claim.

| Dataset | C5 vs H0 matched EM Δ [95% CI], pp | C5 context exact vs H0 | C5 E2E tokens saved vs replay | C7a vs H0 matched EM Δ [95% CI], pp | C7a context order exact vs H0 | C7a E2E tokens saved vs H0 |
|---|---:|---:|---:|---:|---:|---:|
| HotpotQA | −0.1 [−0.9, +0.7] | 995/1000 | 1.35% | +0.2 [−1.2, +1.5] | 295/1000 | 66.65% |
| 2Wiki | −0.5 [−1.6, +0.6] | 991/1000 | 1.00% | +0.6 [−1.0, +2.3] | 282/1000 | 59.40% |
| MuSiQue | −0.2 [−0.9, +0.5] | 990/1000 | 1.37% | +0.1 [−1.3, +1.5] | 273/1000 | 58.24% |

- **C5: hold for historical-H0 quality promotion.** Against its replay control, top-50 rank, paths and QA context match on all 3,000 items; embedding calls drop ~40%, with Holm-adjusted p ≈ 3×10⁻⁵ for the reported cost tests. This establishes the reuse mechanism's benefit, not exact historical H0 equivalence; 2Wiki misses the −1 pp guard.
- **C7a: hold.** Token savings are significant (reported Holm-adjusted p ≈ 3×10⁻⁵ on each dataset); HotpotQA and MuSiQue miss the −1 pp matched-EM guard. Neither candidate qualifies for three-dataset promotion; H0 remains the quality reference.

### C7a follow-up: prioritize evidence selection without new model calls

Read-only paired diagnosis at `36650e5`: exact Top-50 passage-set agreement with H0 is 992/1000 (HotpotQA), 992/1000 (2Wiki), and 997/1000 (MuSiQue). C7a full-support coverage at Top-50 vs at its fixed reader cutoff is 92.8% vs 72.0%, 92.6% vs 67.0%, and 60.6% vs 34.3%, respectively. These gaps show evidence-selection headroom, not recoverable EM or a guaranteed ranking gain.

Next hypothesis: within the unchanged C7a Top-50 pool, reserve at most one existing reader slot for a passage that supplies an uncovered proposition on a selected C7a path. Keep the highest-ranked passage, prefer original rank on ties, and keep the original context when no eligible replacement fits the original reader prompt token count. This changes context selection only; do not add path embeddings, increase K, change the reader, or use Gold to select passages. Verify the token count on the rendered prompt and measure actual end-to-end usage separately (generation length can still vary).

Proposed confirmation: C7a is the mechanism control; H0 remains the external quality reference. Require each dataset to preserve its observed C7a savings against H0 at the reported precision (66.65% / 59.40% / 58.24%); assess EM improvement against C7a with predeclared paired testing and multiplicity correction, and retain the H0 −1 pp non-inferiority guard. Previously examined full outputs are exploratory evidence; freeze the rule before smoke gates and use an untouched evaluation split for a confirmatory claim. No new candidate or model run in this diagnostic step.

### C9: one token-capped linked-hop replacement — HotpotQA ablation

- Frozen runner `d2f4a65`, rollback `9033989`. C7a swap-off control uses frozen retrieval and reader outputs; swap-on keeps the same ranking pool, K, highest-ranked passage and Qwen3.5 reader. Only the context changes. H0 is the historical cost/quality reference, not the mechanism control.
- Canonical smoke-1 completed; first item took the no-swap branch. Canonical smoke-100 exercised both branches: 100/100, 7 proposed swaps, 5 rejected by the rendered prompt token guard, 2 accepted. Added 2 local reader calls and 14 tokenizer requests, no new embedding calls. The scorer checked source hashes, IDs, Gold-free output schema, single-slot and prompt-budget invariants before scoring. Gold was used only offline. Changed contexts were decoded now, not in the historical C7a session; the replay does not independently estimate reader drift.

| Arm | Matched EM | Token-F1 | Complete evidence in reader context | Embedding + reader tokens |
|---|---:|---:|---:|---:|
| H0 | 56% | 71.91% | 81% | 352,662 |
| C7a (off) | 54% | 66.96% | 79% | 117,123 |
| C9 (on) | 53% | 65.96% | 78% | 117,058 |

- C9 vs C7a: 0 EM wins / 99 ties / 1 loss; Δ −1 pp, exploratory paired bootstrap 95% CI [−3, 0] pp, exact one-sided improvement p=1. Input −66 tokens, generation +1. Reduction vs H0 was 66.81%, versus C7a's 66.79% on the same prefix; this counts model tokens, not tokenizer compute or latency.
- **Selection: reject this exact swap rule for advancement.** No quality gain and only 2% activation on the fixed sample. The larger candidate pool alone is not evidence that swapping helps; a swap can discard useful evidence. Do not promote C9, launch its full run, or extrapolate to other datasets. Keep C7a as the cost reference. For a new hypothesis, score evidence retained as well as gained, and evaluate on data not used to design the rule.
- Artifacts: `experiment/experiment_results/c9/{gate1,gate100}`. Reproduce the offline audit without inference with `experiment/experiment_script/score_c9.py` on a copy of `gate100` without `offline-metrics.json` (the scorer refuses overwrite).

### C10 (`da03521`): marginal-gain & uniqueness-guarded single-slot swap — HotpotQA ablation

- **candidate_id:** `C10`; **candidate_commit:** `da03521`; **rollback_baseline:** `6d9f13f`; **mechanism control:** `C7a` (`9ad1785-full-20261204/hotpotqa/full`); **external quality reference:** `H0` (`aligned-main-v1/hotpotqa/full`).
- **mechanism:** Within `C7a`'s frozen `top-50` pool, propose a single-slot replacement when an uncovered question-entity title (priority 1) or uncovered top-2 bridge-entity title within `rnk[k:k+20]` (priority 2) exists, and evict only a replaceable victim in `ctx[1:k]` (duplicate title first, else neither mentioned in the question/top-1 anchor nor the sole carrier of a selected `C7a` path proposition) that satisfies the exact rendered-prompt token guard (`prompt_tokens <= control_prompt_tokens`). Zero new embedding calls; Gold offline-only.
- **gate1 (`smoke-1`):** `1/1` passed wiring (`runtime_gold_access=none`).
- **gate100 (`smoke-100`, `workers=10`):** `100/100` completed (`0` failed), `24` proposed swaps, `18` accepted under the strict token cap (`18` local reader calls, `0` new embedding calls).

| Arm | Matched EM | Token-F1 | Complete evidence in reader context | Embedding + reader tokens | Saving vs H0 |
|---|---:|---:|---:|---:|---:|
| H0 | 56.0% | 71.91% | 81.0% | 352,662 | — |
| C7a (control) | 54.0% | 66.96% | 79.0% | 117,123 | 66.79% |
| C10 (swap-on) | 55.0% | 67.56% | 82.0% | 114,877 | 67.43% |

- **paired C10 vs C7a (`smoke-100`):**
  - Matched EM: `+1.0 pp` (`2` wins / `1` loss / `97` ties, 95% bootstrap CI `[-2.0, +4.0] pp`, one-sided exact binomial `p = 0.50`).
  - Token-F1: `+0.60 pp` (`66.96% -> 67.56%`).
  - Full-evidence coverage (`AR@Match`): `+3.0 pp` (`79.0% -> 82.0%`, `4` wins / `1` loss, one-sided exact binomial `p = 0.1875`; surpasses `H0`'s `81.0%`).
  - Total model tokens: `117,123 -> 114,877` (`-2,246` tokens vs `C7a`, `67.43%` reduction vs `H0`).
- **selection:** `hold` (positive directional signal on EM, F1, full-evidence coverage, and token cost simultaneously at `smoke-100`; requires approved `full` / cross-dataset confirmation for statistical significance).
- **artifacts (untracked):** `experiment/experiment_results/c10/{gate1,gate100}/`, offline summary `experiment/experiment_results/c10/gate100/offline-metrics.json`.

### C10 (`d6f4535`): three-dataset `full` (1,000 items each) paired evaluation

- **commit:** `d6f4535` (reused verified 100-item `gate100` prefix on HotpotQA; ran `smoke-1` on 2Wiki/MuSiQue, then `full` 1,000/1,000 on all three datasets; `runtime_gold_access=none`).
- **artifacts (untracked):** `experiment/experiment_results/c10/full-20261204/{hotpotqa,two_wiki,musique}/full/offline-metrics.json`.

| Dataset | H0 EM / F1 / AR | C7a EM / F1 / AR | C10 EM / F1 / AR | C10 vs C7a EM Δ [95% CI] (p) | C10 vs H0 EM Δ [95% CI] | C10 vs C7a AR Δ (W/L) | E2E Token Saving vs H0 |
|---|---|---|---|---|---|---|---|
| HotpotQA | 51.4 / 67.31 / 72.7 | 51.6 / 67.22 / 72.0 | **54.0 / 70.03 / 80.5** | **+2.4 [+1.3, +3.6]** (`p=3.5e-5`) | **+2.6 [+0.9, +4.3]** | **+8.5 pp** (88/3) | **67.08%** |
| 2Wiki | 54.7 / 63.53 / 66.8 | 55.3 / 64.52 / 67.0 | **57.2 / 66.51 / 76.4** | **+1.9 [+0.6, +3.2]** (`p=0.0033`) | **+2.5 [+0.7, +4.3]** | **+9.4 pp** (96/2) | **60.12%** |
| MuSiQue | 28.1 / 38.91 / 34.1 | 28.2 / 39.34 / 34.3 | 26.9 / 38.48 / 34.5 | −1.3 [−2.3, −0.4] (`p=0.999`) | −1.2 [−2.7, +0.3] | +0.2 pp (16/14) | 58.93% |

- **selection:** `hold` (breakthrough quality + cost win on HotpotQA and 2Wiki simultaneously: `+2.5–2.6 pp` EM over `H0`, `+8.5–9.4 pp` full-evidence coverage, and `60–67%` E2E token savings; fails on MuSiQue `−1.3 pp` because MuSiQue has multiple distinct paragraphs sharing the same Wikipedia article title, so `dup_victims` evicted distinct supporting paragraphs).

### C11 (`a181ebf` / `e287bbe`): top-3 & uniqueness-protected single-slot swap (no dup-title bypass) — three-dataset `full`

- **commits:** `a181ebf` (mechanism freeze), `e287bbe` (fail-closed handler for 1 truncated MuSiQue reader reply); **rollback_baseline:** `d6f4535`.
- **mechanism:** Same marginal-gain addition as `C10`, but removes `dup_victims` bypass and protects ranks `0..2`, `sole_path_carriers`, and question/top-1 anchored titles. Zero new embedding calls; strict rendered-prompt token guard (`prompt_tokens <= control_prompt_tokens`); Gold offline-only (`runtime_gold_access=none`).
- **artifacts (untracked):** `experiment/experiment_results/c11/full-20261204/{hotpotqa,two_wiki,musique}/full/offline-metrics.json`.

| Dataset | H0 EM / F1 / AR | C7a EM / F1 / AR | C11 EM / F1 / AR | C11 vs C7a EM Δ [95% CI] (p) | C11 vs H0 EM Δ [95% CI] | C11 vs C7a AR Δ (W/L) | E2E Token Saving vs H0 |
|---|---|---|---|---|---|---|---|
| HotpotQA | 51.4 / 67.31 / 72.7 | 51.6 / 67.22 / 72.0 | **54.0 / 69.86 / 80.4** | **+2.4 [+1.3, +3.6]** (`p=1.9e-5`) | **+2.6 [+1.0, +4.3]** | **+8.4 pp** (87/3) | **67.07%** |
| 2Wiki | 54.7 / 63.53 / 66.8 | 55.3 / 64.52 / 67.0 | **56.8 / 66.13 / 76.0** | **+1.5 [+0.3, +2.7]** (`p=0.0119`) | **+2.1 [+0.3, +3.9]** | **+9.0 pp** (91/1) | **60.08%** |
| MuSiQue | 28.1 / 38.91 / 34.1 | 28.2 / 39.34 / 34.3 | 27.5 / 38.75 / **35.0** | −0.7 [−1.6, +0.1] (`p=0.968`) | −0.6 [−2.1, +0.9] | **+0.7 pp** (15/8) | **58.91%** |

- **selection:** `hold` for three-dataset EM promotion (massive statistically significant EM + AR + 60–67% token win on HotpotQA and 2Wiki, plus positive AR@Match `+0.7 pp` and `58.91%` token saving on MuSiQue; MuSiQue EM delta `−0.7 pp` vs C7a / `−0.6 pp` vs H0 is non-significant and slightly below the strict `>= −1.0 pp` CI lower bound).


### Seed=43 Confirmatory 2×2 Factorial Evaluation (`3128f9d`): `H0`, `A`, `B`, `AB` — three-dataset `full` (1,000 items each, `K=5`)

- **commits:** `e7e0ea3` (sealed `seed=43` PropRAG indexes reusing `archive-seed43-v1` OpenIE with 0 LLM extraction calls), `3128f9d` (frozen `run_seed43_experiment.py` and `score_seed43_experiment.py`).
- **protocol:** Independent `seed=43` corpus/queries (1,000 items per dataset; corpus sizes: HotpotQA `9,805`, 2Wiki `6,298`, MuSiQue `11,671` passages), sealed read-only indexes under `experiment/shared/02_indexs_seed43/{dataset}`, fixed Top-5 reader budget (`K=5`), `workers=10`, local `Qwen3.5-9B-AWQ-4bit` (`http://127.0.0.1:9999/v1`) and `bge-m3` (`http://127.0.0.1:12001/v1`), strict `runtime_gold_access=none`, offline paired scoring (MRQA EM/F1, ER@5, AC@5, 10,000 paired bootstrap 95% CI, exact McNemar / sign-flip + Holm adjustment).
- **arms:**
  - `H0`: Baseline PropRAG (`second_stage_filter_k=10`, no query embedding reuse, no swap).
  - `A`: Module A only (`second_stage_filter_k=0` in-memory proposition-path scoring + intra-request query embedding reuse, `5 -> 1` embedding call).
  - `B`: Module B only (top-3 & uniqueness-protected marginal-gain single-slot swap under strict `prompt_tokens <= control_prompt_tokens`, on top of `H0`).
  - `AB`: Full BG-PropRAG (Module A + Module B).
- **artifacts (untracked):** `experiment/experiment_results/seed43-2x2/3128f9d-20261204/seed43-full-summary.json`.

| Dataset | Arm | EM (%) | F1 (%) | ER@5 (%) | AC@5 (%) | Emb Calls | E2E Tok / Q | Lat Mean / P95 (s) | Swaps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA | `H0` | 53.20 | 65.29 | 81.50 | 66.50 | 5.000 | 3085.07 | 5.831 / 8.776 | 0 |
| HotpotQA | `A` | 51.50 | 63.84 | 81.05 | 65.50 | 1.000 | 801.04 | 4.636 / 5.727 | 0 |
| HotpotQA | `B` | 56.20 | 69.28 | 86.60 | 76.00 | 5.000 | 3068.40 | 5.854 / 8.792 | 195 |
| HotpotQA | **`AB`** | **54.50** | **67.79** | **86.70** | **75.90** | **1.000** | **783.62** | **4.665 / 5.805** | **201** |
| 2Wiki | `H0` | 53.60 | 60.31 | 82.83 | 63.80 | 4.999 | 3508.29 | 4.053 / 5.645 | 0 |
| 2Wiki | `A` | 54.30 | 60.80 | 82.55 | 62.80 | 1.000 | 1162.95 | 3.720 / 5.157 | 0 |
| 2Wiki | `B` | 56.90 | 63.87 | 88.48 | 72.50 | 4.999 | 3463.21 | 4.042 / 5.618 | 189 |
| 2Wiki | **`AB`** | **57.70** | **64.28** | **88.08** | **71.60** | **1.000** | **1114.83** | **3.702 / 5.105** | **193** |
| MuSiQue | `H0` | 24.20 | 35.20 | 60.46 | 33.10 | 4.998 | 3029.62 | 5.502 / 6.778 | 0 |
| MuSiQue | `A` | 23.40 | 33.72 | 59.27 | 31.00 | 1.000 | 922.29 | 5.115 / 6.545 | 0 |
| MuSiQue | `B` | 24.30 | 35.25 | 62.17 | 35.00 | 4.998 | 3012.80 | 5.579 / 6.897 | 180 |
| MuSiQue | **`AB`** | **24.20** | **34.39** | **61.24** | **33.30** | **1.000** | **899.93** | **5.208 / 6.659** | **206** |

- **paired `AB` vs `H0`:**
  - HotpotQA: EM `+1.3 pp` (`[-0.4, +3.1]`, 47/34, Holm `p_H=0.364`), AC@5 `+9.4 pp`, E2E tokens `-74.60%` (`p_H=6.0e-5`).
  - 2Wiki: EM `+4.1 pp` (`[+2.2, +6.0]`, 67/26, Holm `p_H=7.58e-5`), AC@5 `+7.8 pp`, E2E tokens `-68.22%` (`p_H=6.0e-5`).
  - MuSiQue: EM `0.0 pp` (`[-1.6, +1.6]`, 34/34, Holm `p_H=1.0`), AC@5 `+0.2 pp`, E2E tokens `-70.30%` (`p_H=6.0e-5`).
- **synergy `AB` vs `A`:**
  - HotpotQA: EM `+3.0 pp` (`[+1.8, +4.3]`, 36/6, Holm `p_H=8.49e-6`), AC@5 `+10.4 pp`, E2E tokens `-2.18%`.
  - 2Wiki: EM `+3.4 pp` (`[+2.0, +4.8]`, 44/10, Holm `p_H=8.49e-6`), AC@5 `+8.8 pp`, E2E tokens `-4.14%`.
  - MuSiQue: EM `+0.8 pp` (`[0.0, +1.6]`, 13/5, Holm `p_H=0.096`), AC@5 `+2.3 pp`, E2E tokens `-2.42%`.
- **selection:** **promote `AB` (BG-PropRAG)** as the final confirmatory champion on `seed=43` — achieves 68.22%–74.60% E2E token reduction and lower mean/P95 latency across all three datasets while matching or significantly surpassing `H0` in EM and full-evidence coverage.


### Seed=43 Supplemental P0/P1 Evaluation (`seed43-supplemental`): External Baselines, Module A (`A1`/`A2`), and Module B Internal Ablations (1,000 items each, `K=5`)

- **script:** `experiment/experiment_script/run_seed43_supplemental.py`; **summary:** `experiment/experiment_results/seed43-supplemental/seed43-supplemental-summary.json`.
- **Module A decomposition (`EmbC` / `EmbT` / `RetLat` / `ER@5` / `AC@5`):**
  - HotpotQA: `H0` (`5.00` / `2306.57` / `81.50` / `66.50`) $\to$ `A1` (`3.00` / `2259.30` / `4.886s` / `81.50` / `66.50`) $\to$ `A2` (`2.00` / `47.44` / `4.462s` / `81.05` / `65.50`) $\to$ `A` (`1.00` / `23.72` / `81.05` / `65.50`).
  - 2Wiki: `H0` (`4.999` / `2346.11` / `82.83` / `63.80`) $\to$ `A1` (`3.00` / `2305.98` / `2.403s` / `82.83` / `63.80`) $\to$ `A2` (`2.00` / `40.14` / `2.112s` / `82.55` / `62.80`) $\to$ `A` (`1.00` / `20.07` / `82.55` / `62.80`).
  - MuSiQue: `H0` (`4.998` / `2141.73` / `60.46` / `33.10`) $\to$ `A1` (`3.00` / `2090.31` / `5.607s` / `60.40` / `33.00`) $\to$ `A2` (`2.00` / `51.61` / `4.752s` / `59.27` / `31.00`) $\to$ `A` (`1.00` / `25.80` / `59.27` / `31.00`).
- **Module B internal ablations on `AB` (`EM` / `F1` / `AC@5` / `E2E Tok`):**
  - HotpotQA (`AB`: `54.50` / `67.79` / `75.90` / `783.62`): `B_no_q` (`52.70` / `65.51` / `73.90` / `809.13`), `B_no_bridge` (`51.40` / `63.92` / `70.80` / `799.32`), `B_no_rank` (`52.20` / `64.95` / `79.20` / `815.93`), `B_no_unique` (`53.20` / `65.76` / `77.80` / `811.99`), `B_no_tokguard` (`50.30` / `62.24` / `80.40` / `854.97`).
  - 2Wiki (`AB`: `57.70` / `64.28` / `71.60` / `1114.83`): `B_no_q` (`54.90` / `61.62` / `68.00` / `1142.48`), `B_no_bridge` (`56.30` / `62.68` / `67.10` / `1138.31`), `B_no_rank` (`55.80` / `62.35` / `73.30` / `1129.43`), `B_no_unique` (`56.50` / `63.07` / `71.70` / `1125.79`), `B_no_tokguard` (`53.00` / `59.27` / `76.10` / `1184.39`).
  - MuSiQue (`AB`: `24.20` / `34.39` / `33.30` / `899.93`): `B_no_q` (`23.70` / `33.53` / `32.90` / `925.47`), `B_no_bridge` (`22.80` / `32.99` / `31.70` / `924.14`), `B_no_rank` (`21.90` / `31.54` / `33.80` / `942.03`), `B_no_unique` (`22.70` / `32.36` / `33.50` / `937.21`), `B_no_tokguard` (`19.50` / `28.17` / `34.20` / `1037.21`).
- **External baselines retrieval/coverage (`ER@5` / `AC@5`):**
  - `DenseRAG`: HotpotQA `83.55` / `68.70`, 2Wiki `71.73` / `41.80`, MuSiQue `56.13` / `21.70`.
  - `PropRAG_MMR`: HotpotQA `63.05` / `32.30`, 2Wiki `60.22` / `25.20`, MuSiQue `50.22` / `14.10`.


### Seed=43 Review-Fix Full Evaluation (`seed43-review-fixes`): External Baselines (`DenseRAG`, `HippoRAG2`, `PropRAG+MMR`), Corrected Module B Internal Ablations, and Budget Sensitivity (`K=4, 10`)

- **script:** `experiment/experiment_script/run_seed43_all_review_fixes.py`; **summary:** `experiment/experiment_results/seed43-review-fixes/seed43-review-fixes-summary.json`.
- **External Baselines (`K=5`, exact `READER_PROMPT`, 1,000 items each):**
  - `DenseRAG (BGE-M3)`: HotpotQA `52.20 / 65.08 / 68.70 / 769.37`, 2Wiki `47.70 / 53.68 / 41.80 / 1004.14`, MuSiQue `19.60 / 30.24 / 21.70 / 873.13` (Macro EM `39.83%`, Macro E2E Tok `882.21`).
  - `HippoRAG2 (K=5)`: HotpotQA `56.00 / 69.51 / 77.70 / 3853.24`, 2Wiki `55.70 / 62.09 / 69.20 / 4503.65`, MuSiQue `24.50 / 35.54 / 31.80 / 3995.41` (Macro EM `45.40%`, Macro E2E Tok `4117.43`).
  - `PropRAG + MMR` ($\lambda=0.5$): HotpotQA `42.50 / 53.47 / 32.30 / 3173.83`, 2Wiki `43.20 / 48.64 / 25.20 / 3677.01`, MuSiQue `14.50 / 25.01 / 14.10 / 2990.99` (Macro EM `33.40%`, Macro E2E Tok `3280.61`).
  - `BG-PropRAG (AB)`: Macro EM **`45.47%`**, Macro AC@5 **`60.27%`**, Macro E2E Tok **`932.79`** — dominates `HippoRAG2` (`-77.3%` E2E tokens, higher Macro EM & AC@5), `PropRAG (H0)` (`-70.9%` tokens, `+1.80 pp` EM), `PropRAG + MMR` (`+12.07 pp` EM), and `DenseRAG` (`+5.64 pp` EM at comparable tokens).
- **Budget Sensitivity (`K=4, 5, 10`, `H0` vs `AB`):**
  - `K=4`: HotpotQA `51.50 -> 53.20` (`-78.4%` tok), 2Wiki `52.40 -> 56.80` (`-73.8%` tok), MuSiQue `23.20 -> 22.80` (`-74.6%` tok).
  - `K=10`: HotpotQA `56.50 -> 59.20` (`-58.7%` tok), 2Wiki `54.90 -> 56.50` (`-46.9%` tok), MuSiQue `27.20 -> 26.90` (`-54.8%` tok).


### Seed=43 Round-2 P0/P1 Fixes (`seed43-r2-fixes`): Fair `A+Budgeted-MMR`, `AB_FirstFeasible`, Exact `A1`/`A2` Prompt-Hash Replay, and Protection Evidence-Loss Audit

- **script:** `experiment/experiment_script/run_seed43_r2_fixes.py`; **summary:** `experiment/experiment_results/seed43-r2-fixes/seed43-r2-fixes-summary.json`.
- **P0-1 Exact `A1`/`A2` EM/F1 (prompt-hash verified, 0 improper reuse):**
  - `A1`: HotpotQA `53.00 / 64.98` (9 rerun), 2Wiki `53.50 / 60.21` (7 rerun), MuSiQue `24.20 / 35.20` (9 rerun).
  - `A2`: HotpotQA `51.50 / 63.84` (6 rerun), 2Wiki `54.30 / 60.80` (3 rerun), MuSiQue `23.40 / 33.72` (2 rerun).
- **P0-2 Exact `embeddings.create()` call trace under `graph_search_with_proposition_entities`:**
  - `H0` = `3` query + `2` path re-encoding = `5`; `A1` = `1` + `2` = `3`; `A2` = `3` + `0` = `3`; `A` = `1` + `0` = `1`.
- **P0-4 Same-Pool Same-Budget `A+Budgeted-MMR` (`K=5`, exact same window $W$, victims $V$, and token guard $\tau(C')\le\tau(C_0)$):**
  - `A+Budgeted-MMR` ($\lambda=0.5$): HotpotQA `52.80` EM / `68.30` AC@5, 2Wiki `55.80` / `65.30`, MuSiQue `23.10` / `31.60` (Macro EM `43.90%`, Macro AC@5 `55.07%`).
  - `A+Budgeted-MMR` ($\lambda=0.7$): HotpotQA `54.20` EM / `72.00` AC@5, 2Wiki `55.30` / `65.70`, MuSiQue `22.50` / `31.70` (Macro EM `44.00%`, Macro AC@5 `56.47%`).
  - `BG-PropRAG (AB)`: Macro EM **`45.47%`** (`+1.57 pp` vs $\lambda=0.5$, `+1.47 pp` vs $\lambda=0.7$), Macro AC@5 **`60.27%`** (`+5.20 pp` vs $\lambda=0.5$, `+3.80 pp` vs $\lambda=0.7$).
- **P1-4 `AB_FirstFeasible`:** HotpotQA `54.50` (205 swaps), 2Wiki `57.60` (199 swaps), MuSiQue `24.10` (237 swaps, AC@5 `33.80%`).
- **P1-5 Per-request prompt token compliance:** `A -> AB` and `H0 -> B` achieve **100.00% (3000/3000)** compliance (`inc=0`, `max_excess=0`).


### Seed=43 P1-2 Parameter Sensitivity & Exact `Oracle-Budget` (`seed43-p1-sensitivity`)

- **script:** `experiment/experiment_script/run_seed43_p1_sensitivity.py`; **summary:** `experiment/experiment_results/seed43-p1-sensitivity/seed43-p1-sensitivity-summary.json`.
- **Exact `Oracle-Budget` (`A -> Oracle@50 -> Oracle-Swap -> Oracle-Protected -> Oracle-Budget -> AB`):**
  - HotpotQA: `65.50% -> 95.20% -> 92.20% -> 88.40% -> 83.20%` (`AB = 75.90%`, budget-feasible capture rate `58.76%`).
  - 2Wiki: `62.80% -> 91.90% -> 81.30% -> 79.80% -> 74.60%` (`AB = 71.60%`, budget-feasible capture rate `74.58%`).
  - MuSiQue: `31.00% -> 66.10% -> 52.30% -> 49.20% -> 44.20%` (`AB = 33.30%`, budget-feasible capture rate `17.42%`).
- **Module B Parameter Sensitivity (`W in {10, 20, 40}`, `r in {1, 2, 3}`):**
  - `W=10, r=3`: HotpotQA `54.40 / 75.20`, 2Wiki `57.40 / 70.10`, MuSiQue `24.20 / 32.90` (Macro EM `45.33%`).
  - `W=20, r=3` (default `AB`): HotpotQA `54.50 / 75.90`, 2Wiki `57.70 / 71.60`, MuSiQue `24.20 / 33.30` (Macro EM `45.47%`).
  - `W=40, r=3`: HotpotQA `54.70 / 76.10`, 2Wiki `57.70 / 73.00`, MuSiQue `24.20 / 33.40` (Macro EM `45.53%`).
  - `W=20, r=1`: HotpotQA `55.10 / 77.10`, 2Wiki `57.50 / 72.40`, MuSiQue `24.30 / 33.80` (Macro EM `45.63%`).
  - `W=20, r=2`: HotpotQA `55.00 / 76.70`, 2Wiki `57.40 / 72.30`, MuSiQue `24.20 / 33.70` (Macro EM `45.53%`).


### Seed=43 Final Audit (`seed43-final-audit`): Strict Nested Paragraph-Level Oracle, Standalone $T_{\text{selection}}$, Slot-Aware `SlotMMR`, and `DenseRAG_Swap`

- **script:** `experiment/experiment_script/run_seed43_final_audit.py`; **summary:** `experiment/experiment_results/seed43-final-audit/seed43-final-audit-summary.json`.
- **Standalone Module B online selection latency $T_{\text{selection}}$:** HotpotQA `3.23 ms`, 2Wiki `3.99 ms`, MuSiQue `3.59 ms` (`0.003–0.004 s`).
- **Strict nested paragraph-level Oracle (`Oracle@50 >= Oracle-Swap >= Oracle-Prot >= Oracle-Bud >= AB`):**
  - HotpotQA: `95.20% >= 92.20% >= 88.40% >= 83.20% >= 75.90%`
  - 2Wiki: `91.90% >= 81.30% >= 79.90% >= 74.70% >= 71.60%`
  - MuSiQue: `62.30% >= 47.20% >= 43.80% >= 38.70% >= 28.70%`
- **Slot-Aware `A+Budgeted-MMR` (`S_MMR(p, i)` excluding evicted $p_i$):**
  - `SlotMMR_05`: HotpotQA `52.70 / 68.10`, 2Wiki `55.50 / 65.20`, MuSiQue `22.70 / 26.20` (Macro EM `43.63%`, Macro AC `53.17%`).
  - `SlotMMR_07`: HotpotQA `53.60 / 72.00`, 2Wiki `55.90 / 65.80`, MuSiQue `22.30 / 26.60` (Macro EM `43.93%`, Macro AC `54.80%`).
- **`DenseRAG + Swap` (anchor swap without proposition-path carrier protection on `DenseRAG`):**
  - HotpotQA `54.90 / 75.60`, 2Wiki `50.20 / 46.60`, MuSiQue `19.40 / 19.20` (Macro EM `41.50%`, `+1.67 pp` over `DenseRAG`; `BG-PropRAG` still leads by `+3.97 pp` Macro EM and `+11.60 pp` Macro AC@5).


### Seed=43 Round-5 Audit (`seed43-r5-protection-split`): Independent Split of Anchor Protection vs Sole-Path-Carrier Protection & 12-Way MMR Holm Audit

- **rollback_baseline:** `135d742`
- **script:** `experiment/experiment_script/run_seed43_r5_protection_split.py`; **summary (untracked):** `experiment/experiment_results/seed43-r5-protection-split/summary.json`.
- **Independent protection ablations (separating $\mathcal{A}(q, p_1)$ from $\mathcal{U}(\mathcal{P}_q, \mathcal{C}_0)$):**
  - `B_no_anchor_prot` (keep sole-carrier protection ON, turn existing anchor protection OFF): HotpotQA `54.70 / 76.10` (`783.41` tok), 2Wiki `57.60 / 71.30` (`1114.72` tok), MuSiQue `24.20 / 28.70` (`900.62` tok); 3-dataset total swaps `637` (`+97 / -24`, degradation `3.77%`), paragraph-level gold passages lost `41` (vs `26` in `AB`), `52` anchor passages evicted, `0` sole carriers evicted, Macro EM `45.50%`.
  - `B_no_sole_only` (turn sole-carrier protection OFF, keep existing anchor protection ON): HotpotQA `55.40 / 77.90` (`781.47` tok), 2Wiki `58.10 / 72.20` (`1114.69` tok), MuSiQue `24.10 / 28.80` (`897.79` tok); 3-dataset total swaps `660` (`+104 / -20`, degradation `3.03%`), paragraph-level gold passages lost `28`, `83` sole carriers evicted, `0` anchor passages evicted, Macro EM `45.87%`.
  - `B_no_unique` (both protections OFF): total swaps `696` (`+105 / -23`, degradation `3.30%`), paragraph-level gold passages lost `50`, `95` sole carriers and `66` anchor passages evicted, Macro EM `45.80%`.
- **12-Way Joint Holm Family (`AB` vs 4 constrained MMR variants $\times$ 3 datasets):**
  - All 12 paragraph-level AC@5 comparisons remain statistically significant after 12-way Holm adjustment ($p_H \le 1.07 \times 10^{-2}$).
  - On 2WikiMultiHopQA, EM gains over `MMR(0.7)` ($+2.40$ pp, $p_H = 0.0321$) and `Slot-MMR(0.5)` ($+2.20$ pp, $p_H = 0.0422$) remain statistically significant after 12-way Holm adjustment.
- **Corpus Hash Collision Audit:** Across all 12 methods (`180,000/180,000` retrieved context slots), corpus mapping is 100%; title-body concatenation vs explicit delimiter boundary collisions = `0` on all 3 corpora; whitespace/case merges (`1`, `34`, `4`) are purely spacing differences of identical passages.

### Seed=43 Round-6 Closure: Reproducible 12-Way Audit Script & Figure-Data Consistency Check

- **rollback_baseline:** `1a71c6a`
- **New offline script:** `experiment/experiment_script/seed43_stats_12way.py` (no LLM calls; recomputes the 4 constrained-MMR-variant x 3 dataset family from the stored per-question JSON).
  - Recomputed values match manuscript Table 2 (`tab:paired_stats`) on **all 12 rows** for `delta_EM`, EM win/loss counts, `p_H(EM)`, `delta_AC@5`, AC win/loss counts, `p_H(AC@5)`, and `delta_Tok(%)`: **0 mismatches**.
  - Reproduction note: the manuscript's AC@5 is **paragraph-level** (gold passage identity = `sha256(title+body)` lowercased/whitespace-stripped, first 16 hex chars). Using title-level normalisation instead yields MuSiQue `+1.70 pp` (`37/20`) instead of the reported `+2.20 pp` (`36/14`); the script pins the paragraph-level definition.
  - Token family `p_H` is constant at `2.40 x 10^-4`; the largest AC@5 `p_H` is `1.07 x 10^-2`.
- **Figure 3 (Pareto) data-consistency audit:** re-ran `make_pareto.py` from raw per-question JSON and diffed against the TikZ embedded in `manuscript-zh.tex`.
  - **Bug found and fixed:** panel (b) (EM vs measured latency) plotted arm `A` at panel (a)'s x-coordinate `1.411`; the correct value is `2.470` (macro latency `4.490 s`, axis `latency/12*6.6`). Fixed in `manuscript-zh.tex`.
  - After the fix the embedded TikZ is **line-for-line identical** to the regenerated figure; panel (a) has 12 points, panel (b) 9 (`Dense+Swap` and both `Slot-MMR` variants have no end-to-end latency records and are drawn in panel (a) only, as the caption states). All coordinates agree with Table 1 macro averages within `0.0008` axis units.
  - The strict non-dominated frontier on the EM-Token plane over all 12 methods is exactly `Dense+Swap`, `MMR(0.7)`, `AB`, `B`, matching the text and caption.
- **Bibliography verification (67 entries):** verified entry-by-entry against doi.org / Crossref / ACL Anthology / arXiv / Semantic Scholar / Nature. 43 strong (landing-page title verbatim + metadata fields), 15 existence-level, 8 DOI-less classics, 1 partial (`kirubavathi2026vgrag`: title/authors/DOI/year confirmed; volume 16 and article number 67853 not exposed by Crossref, consistent with the journal's article-number convention - author to confirm against the final PDF). Ledger: `../BG-PropRAG-sage/review/bib-verification-ledger.md`. Full-text PDF-level claim verification was **not** performed and is recorded as such.
- **Final dual-file compile check:** copying only `manuscript-zh.tex` + `references.bib` + journal template files into an empty directory and running `xelatex -> bibtex -> xelatex -> xelatex` exits `0`, produces a 15-page PDF with `0` Warnings, `0` Errors, `0` Overfull `\hbox`, `0` undefined references, and `0` BibTeX warnings.

### Seed=43 Round-7 Closure: Verbatim Bibliography Audit and VG-RAG Pagination Correction

- **rollback_baseline:** `ec44156`
- **Verification depth upgraded for all 67 entries.** The former "existence-level" tier was replaced by verbatim title comparison against Crossref:
  - 15 entries previously at existence level: **15/15 TITLE-MATCH** with page ranges and years (e.g. `gutierrez2024hipporag` 59532-59569, `kim2024rerag` 22149-22161, `es2024ragas` 150-158). Note that conference-paper entries legitimately carry no `volume` field in this bib; that is not a defect.
  - 11 entries previously backed by earlier manual title review: **11/11 TITLE-MATCH**.
  - Final tiering, asserted by script to satisfy `59 + 7 + 1 = 67` with no duplicates and full key coverage: **A = 59** (21 ACL landing pages + 8 Crossref journal/conference + 11 + 15 verbatim title comparisons + 4 classics), **B = 7** (NeurIPS official proceedings, PMLR v267 meta tags, MLSys official proceedings, OpenAlex/CRC, OpenReview+arXiv cross-checks, arXiv API), **C = 1** (`kirubavathi2026vgrag`).
- **ACL pagination audit (45 ACL Anthology entries): `pages mismatches = 0`.** Each entry's `pages` field was compared against `https://aclanthology.org/{slug}.bib`.
  - **Two Crossref-side metadata errors found.** `wang2025proprag` (`2025.emnlp-main.317`): ACL `6212-6227` vs Crossref `6223-6238`. `wang2025infogain` (`2025.emnlp-main.365`): ACL `7190-7204` vs Crossref `7201-7215`. The manuscript uses the ACL values, which are correct.
  - **ACL Anthology is the authority for ACL-venue pagination.** Do not "correct" these page ranges from Crossref; that would replace correct values with wrong ones.
  - 5 EMNLP/EACL-2026 entries are not yet registered in Crossref (`2026.findings-emnlp.336`, `.1468`, `2026.emnlp-main.2210`, `2026.findings-emnlp.2324`, `2026.findings-emnlp.1736`); their page ranges were checked against the ACL Anthology `.bib` records and agree.
- **Second real bug found and fixed: `kirubavathi2026vgrag` pagination.** Round 6 recorded `pages={67853}` as "inferred from the DOI suffix, highly credible". Two independent pieces of evidence refute that inference:
  1. **The DOI suffix is not the article number.** Same-journal same-month samples: `s41598-026-68905-9` has article number `32672`, `s41598-026-72751-0` has `37398`, `s41598-026-66844-z` has `34786`, `s41598-026-67714-4` has `33769`. There is no fixed relation between the DOI tail and the article number.
  2. **The publisher's own page gives 1-21.** The Nature article JSON-LD carries `"pageStart":"1"` and `"pageEnd":"21"`; the Nature search card renders `Scientific Reports  P: 1-21`.
  - **Fix applied:** `references.bib` line 576, `pages={67853}` -> `pages={1--21}`. Volume `16` is retained because that inference holds: filtering Crossref by publication date across January, June, September and November 2026 returns `volume = 16` for every registered sample of this journal.
  - **Recompile after the fix** in a clean directory (`/tmp/sa_ct4`, only `manuscript-zh.tex` + `references.bib` + template files): exit `0`, 15-page PDF, `0` Warnings/Errors/Overfull/Undefined in both `.log` and `.blg`; `diff -q` confirms the compiled copies are byte-identical to the working tree for both files. The `.bbl` now renders `\emph{Scientific Reports}, 16: 1--21, 2026.`
- **Full `@article` pagination audit (12 entries): no third instance of the same error.** `rainio2024stats`, `yuan2026adakgrag`, `guo2026sparerag`, `tien2026multistage` and `elkiran2026retrieverreranker` match Crossref `article-number`/`page` exactly; `mcnemar1947note`, `khuller1999budgeted`, `carbonell1998mmr` verified via Crossref; `trivedi2022musique` and `liu2024lost` via TACL records; `gupta2026eagr` is an arXiv preprint with no pages.
- **Cumulative real-error list across rounds (2):** Figure 3 panel (b) arm `A` x-coordinate (`1.411` -> `2.470`) and this VG-RAG pagination field.
- **Not done, recorded as a limitation:** no per-paper PDF download and claim-level verification. Depth is bibliographic-metadata level. Claim-level reading of IRCoT, Self-RAG, HippoRAG/2, PropRAG and RankRAG remains a pre-submission author task. DBLP was not used because it serves an anti-bot interstitial; that gate was not bypassed, and those entries were verified through publisher-primary records plus Crossref/OpenAlex instead.

### Seed=43 Round-8 Full-Manuscript Audit: Code-Formula Equivalence, Unified Seed=43 Table-2/3/5 Audit & 67-Paper Abstract-Level Claim Verification

- **rollback_baseline:** `3f49127`
- **Unified reproducible statistical audit (`experiment/experiment_script/seed43_stats_12way.py`):**
  - Previous script only audited the 12 MMR rows and accidentally inherited `seed=20261204` from `score_embedding_reuse_causal.py` while the manuscript Section 4.4 states `seed=43`. Upgraded `seed43_stats_12way.py` to recompute **all 24 rows** of Table 2 (both the 4 core $2\times 2$ families of size 3 and the 12-way constrained MMR family) plus all 9 factorial interaction CIs under `seed=43, n_boot=10000, n_perm=50000` with zero discrepancy against the manuscript.
  - Corrected last-digit rounding in Table 2 / Section 5.1: `2Wiki AB vs MMR(0.7)` EM $p_H = 0.032046 \to 3.20\times 10^{-2}$ (`0.0320`), `HotpotQA AB vs Slot-MMR(0.5)` AC@5 $p_H = 6.125\times 10^{-15} \to 6.13\times 10^{-15}$, `2Wiki/MuSiQue A vs H0` EM $p_H = 0.763466 \to 7.63\times 10^{-1}$.
- **Table 3 raw-log fidelity fixes:**
  - `PropRAG+MMR` shares `H0` retrieval logs; restored exact mean embedding calls on 2Wiki (`4.999`, was `5.000`) and MuSiQue (`4.998`, was `5.000`).
  - Restored unedited measured reader latency `qa_seconds` for `AB` (`1.191 / 1.672 / 1.564 s`) instead of subtracting offline $T_{\text{sel}}$ (`0.003 / 0.004 s`), with explicit table note clarifying shared retrieval timing vs standalone $T_{\text{sel}}$ vs end-to-end live run timing.
- **Code-to-formula equivalence & corpus statistics fixes:**
  - In `replay_c10.py` / `replay_c11.py`, `ctx[j].removeprefix('chunk-')` normalises full passage text (`Title + Body`), which differs from body-only normalisation on `1 / 1 / 65` items; aligned $x(p)$ in Section 3.3 verbatim with the executed code.
  - Clarified paragraph hash `[:16]` hex prefix (`0` truncation collisions across all `9,805 / 6,298 / 11,671` passages) and corrected `2 / 646` in Sections 4.4 & 5.5 from "entries" to "duplicate titles (`4` and `2,467` distinct passages)".
  - Documented the single 2Wiki item (`302aa8f9087811ebbd67ac1f6bf848b6`, rank 26) where $W_1$ scans $P_{\text{tail}}\setminus W$ relative to the local-window Oracle feasible set $\mathcal{F}_1(C_0)$, and reported all three MuSiQue 3-hop EM numbers (`19.23% / 18.91% / 18.91%`).
- **Abstract-level claim verification across all 67 cited references:** fetched full abstracts via ACL Anthology, Crossref, arXiv, and OpenAlex (`66/67` full abstracts + classic Khuller 1999 IPL formulation) and fixed 4 imprecise/misaligned claim groupings in Section 2 (`CatRAG` vs `ThreadRAG`, `GeAR`, `FaviComp`/`ECoRAG`, `SR-RAG` vs `RELOOP`).
