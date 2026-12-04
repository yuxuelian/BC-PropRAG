# Path-Compact C1

Rollback aab5c58. Fixed ranked passages, original reader prompt and Qwen3.5-9B loopback; change only extractive sentence selection in passages supporting linked path edges. No Gold or answer is passed to the selector. Historical aligned-main-v1 traces supply evidence, not answer/cost controls; reissue the unchanged reader locally. This is reader-only and does not estimate end-to-end latency. Primary endpoint: paired mean total generation tokens decreases on each of HotpotQA, 2Wiki and MuSiQue, with Holm-adjusted p<0.05 across three paired sign-flip tests. Quality guard for promotion: paired 95% lower bound for EM difference ≥−1 pp; smoke-100 is preliminary only. Use canonical prefix; report unchanged questions in denominator. No full without post-smoke approval.

Earlier one-slot path promotion had coverage wins/losses 9/7, 2/1 and 12/6 respectively and is not enabled here.
