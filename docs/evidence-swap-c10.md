# Evidence-Swap C10: Marginal-Gain & Uniqueness-Guarded Single-Slot Swap (HotpotQA Ablation)

- **Rollback baseline:** `6d9f13f` (`Record C9 HotpotQA paired ablation and offline audit`)
- **Mechanism control:** `C7a` (`inmem-path-c7/9ad1785-full-20261204/hotpotqa/full`, swap-off)
- **External quality reference:** `H0` (`aligned-main-v1/hotpotqa/full`)
- **Candidate ID:** `C10`
- **Hypothesis:**
  - `C9` (`d2f4a65`) failed (`0` wins / `1` loss, `2/100` swaps) because it only checked top-5 path gaps and evicted the lowest non-anchor slot without checking whether the evicted passage provided irreplaceable evidence.
  - `C10` scores both **marginal evidence gained** (Priority 1: uncovered question-entity title in `C7a` `top-50`; Priority 2: uncovered bridge-entity title mentioned in the top-2 anchor passages within `rnk[k:k+20]`) and **evidence retained** (only evict a passage in `ctx[1:k]` that is either a duplicate title or neither mentioned in the question/top-1 anchor nor the sole carrier of a selected `C7a` path proposition), selecting the lowest-ranked replaceable victim that preserves the exact rendered-prompt token guard (`prompt_tokens <= control_prompt_tokens`).
- **Scope & endpoints:** HotpotQA-only ablation (`smoke-1` -> `smoke-100`, `--workers=10`, zero new embedding calls, Gold offline-only). Preserve `C7a`'s `66.65%` token reduction vs `H0` and evaluate paired EM / Token-F1 / full-evidence coverage vs `C7a`. No `full` run without post-`smoke-100` approval.
