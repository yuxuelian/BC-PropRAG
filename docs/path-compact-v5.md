# Path-Compact C6: Abbreviation-Safe Entity & Cue Preserving Selection (`protect_top=2`)

- **Rollback baseline:** `8f3b355` (`Record C5 smoke-100 causal embedding reuse audit in ledger and register`)
- **Current quality champion:** `H0` (`aligned-main-v1`)
- **Candidate ID:** `C6`
- **Diagnosis of C3/C4 (`9ad4211` / `f60e25b`):**
  1. `re.split(r'(?<=[.!?])\s+', body)` split inside abbreviations such as `U.S. state of Montana.`, dropping the trailing clause (`5ade279e5542992fa25da6fa`).
  2. `compact_passage_conservative` did not explicitly preserve sentences containing path-edge entities (`entity_connections`) or question named entities/relation words (`3hop1__106845_5188_86687`).
- **Mechanism (`selector='entity_safe'`, `protect_top=2`):**
  - Keep top-2 ranked passages verbatim; touch only rank `>= 2` passages supporting an entity-connected path hop (`>= 4` abbreviation-safe sentences).
  - Retain lead and final sentences, all numeric/date/comparison/ordering/negation cue sentences, all sentences containing path-edge entities or question named entities, all sentences sharing `>= 2` content words (`\w{4,}`) with the question, and the top lexical match for the question and each linked proposition, in original order without rewriting.
- **Pre-registered endpoints (`smoke-100` across `hotpotqa`, `two_wiki`, `musique`):**
  - Primary cost endpoint: paired reader total tokens decrease on all three datasets with Holm-adjusted sign-flip `p < 0.05`.
  - Quality non-inferiority guard: paired EM 95% bootstrap CI lower bound `>= -1.0 pp` on every dataset. Per Handoff Priority 2, if this conservative selector still fails the quality guard on any dataset, abandon extractive text compression and pivot to retrieval/evidence selection (`C7`/`C8`).
