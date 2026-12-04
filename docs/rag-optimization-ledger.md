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
