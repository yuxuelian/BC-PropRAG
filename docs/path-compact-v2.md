# Path-Compact C2: conservative deletion

Rollback 2d0909c. v1 removed all sentences except the lead and one best lexical match, causing HotpotQA EM 56→53 despite 5.64% token savings. v2 keeps lead, final sentence, every sentence with digits or ordering/negation cues, plus one best match for the question and each linked path proposition. It only touches passages supporting a linked path edge; reader, model, prompt, ranking and K stay fixed. Quality guard: HotpotQA EM paired 95% lower bound >= -1 pp and token reduction significant. Run HotpotQA smoke-1 then fixed 100 before any other dataset.
