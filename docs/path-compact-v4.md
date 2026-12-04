# Path-Compact C4: protected top-3

Rollback 9ad4211. v3 (protect top-2) reduced reader tokens significantly on all three datasets, with Hotpot 53→53 and 2Wiki 53→54 EM, but MuSiQue 29→28 (paired CI [-3,0]). v4 keeps the first three ranked passages verbatim and compresses only later path-linked passages, same conservative selector. HotpotQA/2Wiki/MuSiQue smoke-100; require token reduction p<0.05 and EM paired 95% lower bound >=−1 pp on every dataset. If one dataset fails, reject rather than choosing a per-dataset setting after seeing results.
