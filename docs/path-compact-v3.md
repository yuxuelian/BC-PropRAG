# Path-Compact C3: protected top passages

Rollback af01b58. v1 compression saved 5.64% reader tokens on HotpotQA but EM 56→53; conservative v2 saved 2.9% but EM 53→51. v3 keeps the first two ranked passages verbatim and applies conservative deletion only to later path-linked passages. This protects the passages most likely to contain direct answer evidence. Same reader, prompt, model, K and ranking. HotpotQA smoke-100 must satisfy token reduction p<0.05 and EM CI lower bound ≥−1 pp before running 2Wiki/MuSiQue.
