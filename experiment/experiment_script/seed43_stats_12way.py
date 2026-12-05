#!/usr/bin/env python3
"""Round-5 P0-2: 12-way MMR-family paired significance audit (reproducible).

Comparison family (defined in manuscript section 4.4):
    4 MMR variants x 3 datasets = 12 paired comparisons
      variants : MMR(0.5), MMR(0.7), Slot-MMR(0.5), Slot-MMR(0.7)
      base     : BG-PropRAG (AB)
    metrics    : paragraph-level AC@5, exact match (EM), end-to-end tokens

Statistics per comparison:
  * McNemar exact two-sided p on EM win/loss question counts
  * 95% paired bootstrap CI of the mean difference (10000 resamples, uncorrected)
  * two-sided sign-flip permutation p (50000 sign flips)
  * Holm adjustment across each 12-element family separately for
    EM / AC@5 / tokens (reported as p_H)

Metric definitions (identical to the manuscript):
  * EM         : MRRQA normalised exact match against gold answers/aliases
  * paragraph-level AC@5 : every gold paragraph (sha256 identity of title+body)
                 present among the 5 retrieved context slots
  * tokens     : end-to-end billed token count (embedding + LLM in/out)

Inputs (offline only, no LLM calls):
  * AB arms        : seed43-2x2/3128f9d-20261204/{ds}/{AB,full}/items/*.json
  * MMR/Slot arms  : seed43-2x2/3128f9d-20261204/{ds}/{MMR_05,MMR_07}/full/items/*.json
                     seed43-final-audit/{ds}/{SlotMMR_05,SlotMMR_07}/full/items/*.json
  * queries        : seed43-archive.queries.jsonl (first 1000 per dataset)

Usage:
  python seed43_stats_12way.py [--out summary.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1] / 'BG-PropRAG-code'
EXP_SCRIPT = CODE_ROOT / 'experiment' / 'experiment_script'
sys.path.insert(0, str(EXP_SCRIPT))

from score_embedding_reuse_causal import (  # noqa: E402
    holm_adjust,
    mrqa_scores,
    paired_bootstrap_ci_pp,
    sign_flip_p_one_sided_decrease,
)

RES_ROOT = CODE_ROOT / 'experiment' / 'experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2' / '3128f9d-20261204'
R2_FIXES = RES_ROOT / 'seed43-r2-fixes'
FINAL_AUDIT = RES_ROOT / 'seed43-final-audit'
SEED43_Q_ROOT = CODE_ROOT.parent / 'BG-HippoRAG2-code' / 'experiment' / 'sder-rag' / 'shared' / 'sample-audit-v1'
ORIG_ROOT = Path('/home/kaibo/old-2t/original_dataset')
IDX_ROOT = CODE_ROOT / 'experiment' / 'shared' / '02_indexs_seed43'

VARIANTS = {
    'MMR_05': (R2_FIXES, 'A_BudgetedMMR_05'),          # A + Budgeted-MMR lambda=0.5
    'MMR_07': (R2_FIXES, 'A_BudgetedMMR_07'),          # A + Budgeted-MMR lambda=0.7
    'SlotMMR_05': (FINAL_AUDIT, 'SlotMMR_05'),          # slot-aware MMR lambda=0.5
    'SlotMMR_07': (FINAL_AUDIT, 'SlotMMR_07'),          # slot-aware MMR lambda=0.7
}
DATASETS = ('hotpotqa', 'two_wiki', 'musique')


def title_lower(ck: str) -> str:
    return ck.removeprefix('chunk-').split('\n', 1)[0].strip().lower()


def norm_para(title: str, body: str) -> str:
    """Paragraph identity used by the manuscript's paragraph-level AC@5:
    sha256 of the whitespace-stripped lowercased title+body, truncated to 16 hex chars.
    Mirrors ``run_seed43_final_audit.norm_para``.
    """
    return hashlib.sha256(re.sub(r'\s+', '', f'{title}{body}'.lower()).encode('utf8')).hexdigest()[:16]


def key_to_para_id(ck: str) -> str:
    raw = ck.removeprefix('chunk-')
    t, b = raw.split('\n', 1) if '\n' in raw else (raw, '')
    return norm_para(t, b)


def load_gold_para_and_ans(ds: str, corpus_pids: set[str]) -> dict[str, tuple[list[str], set[str]]]:
    """Return {qid: (gold_answers, gold paragraph ids)} -- the paper's AC@5 gold unit."""
    import pyarrow.parquet as pq
    out: dict[str, tuple[list[str], set[str]]] = {}
    if ds == 'hotpotqa':
        for r in pq.read_table(ORIG_ROOT / 'hotpot_qa/distractor/validation-00000-of-00001.parquet').to_pylist():
            sup_t = set(r['supporting_facts']['title'])
            t_b = {t: ' '.join(s) for t, s in zip(r['context']['title'], r['context']['sentences'])}
            out[r['id']] = ([r['answer']], {norm_para(t, t_b[t]) for t in sup_t if t in t_b})
    elif ds == 'two_wiki':
        for r in json.loads((ORIG_ROOT / '2wikimultihopqa/dev.json').read_text()):
            sup_t = {p[0] for p in r['supporting_facts']}
            g_p: set[str] = set()
            for st in sup_t:
                cands = [norm_para(c[0], ' '.join(c[1])) for c in r['context'] if c[0] == st]
                in_c = [pid for pid in cands if pid in corpus_pids]
                g_p.add(in_c[0] if in_c else cands[0])
            out[r['_id']] = ([r['answer']], g_p)
    elif ds == 'musique':
        for line in (ORIG_ROOT / 'musique/musique_ans_v1.0_dev.jsonl').read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ans = [r['answer']] + list(r.get('answer_aliases', []))
            g_p = {norm_para(p['title'], p['paragraph_text']) for p in r['paragraphs'] if p.get('is_supporting')}
            out[r['id']] = (ans, g_p)
    return out


def exact_two_sided_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, p)


def two_sided_sign_flip_p(diffs: list[float], n_perm: int = 50000, seed: int = 20261204) -> float:
    """Two-sided Monte-Carlo sign-flip permutation test on the paired mean difference.

    Vectorised: draws the full (n_perm, n) sign matrix in one call, matching the
    convention of ``sign_flip_p_one_sided_decrease`` in
    ``score_embedding_reuse_causal.py``.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    obs = abs(float(arr.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(arr)))
    perm_means = (signs * arr).mean(axis=1)
    exceed = int(np.sum(np.abs(perm_means) >= obs - 1e-12))
    return (exceed + 1) / (n_perm + 1)


_EM_CACHE: dict[tuple[str, str], float] = {}


def em_cached(ds: str, qid: str, answer: str, gold_ans: tuple[str, ...]) -> float:
    """Cache EM per (dataset, qid, prediction) triple; the gold side is fixed."""
    ck = (ds + '|' + qid, answer)
    hit = _EM_CACHE.get(ck)
    if hit is None:
        hit = mrqa_scores(answer, list(gold_ans))[0]
        _EM_CACHE[ck] = hit
    return hit


def eval_arm_items(items_dir: Path, qids: list[str], gold_map: dict, ds: str = '') -> dict:
    ems, acs, toks = [], [], []
    for qid in qids:
        rec = json.loads((items_dir / f'{qid}.json').read_text(encoding='utf8'))
        if rec.get('runtime_gold_access') != 'none' or rec.get('status') != 'success':
            raise ValueError(f'audit fail on {qid}')
        g_ans, g_pids = gold_map[qid]
        em = em_cached(ds, qid, rec['answer'], g_ans)
        ctx_pids = {key_to_para_id(k) for k in rec['qa_context_keys']}
        ac = float(g_pids <= ctx_pids) if g_pids else 0.0
        ems.append(em); acs.append(ac)
        toks.append(float(rec['cost']['total_tokens']))
    return {'em': ems, 'ac': acs, 'tok': toks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE / 'seed43-12way-summary.json')
    ap.add_argument('--n', type=int, default=1000)
    args = ap.parse_args()

    report: dict = {'split': 'seed43', 'family': '4 MMR variants x 3 datasets',
                    'metrics': ['em', 'ac5', 'tokens'], 'comparisons': {}}
    families: dict[str, dict[str, float]] = {m: {} for m in ('em', 'ac5', 'tokens')}

    for ds in DATASETS:
        qpath = SEED43_Q_ROOT / ds / 'seed43-archive.queries.jsonl'
        qids = [json.loads(x)['id'] for x in qpath.read_text(encoding='utf8').splitlines() if x.strip()][:args.n]
        docs = json.loads((IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs']
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)
        ab = eval_arm_items(BASE_2X2 / ds / 'AB' / 'full' / 'items', qids, gold_map, ds)
        for var, (root, arm_name) in VARIANTS.items():
            arm = eval_arm_items(root / ds / arm_name / 'full' / 'items', qids, gold_map, ds)
            print(f'  [{ds}] AB vs {var} done', flush=True)
            em_d = [x - y for x, y in zip(ab['em'], arm['em'])]
            ac_d = [x - y for x, y in zip(ab['ac'], arm['ac'])]
            tok_d = [x - y for x, y in zip(ab['tok'], arm['tok'])]
            wins = sum(1 for x in em_d if x > 0)
            losses = sum(1 for x in em_d if x < 0)
            ac_wins = sum(1 for x in ac_d if x > 0)
            ac_losses = sum(1 for x in ac_d if x < 0)
            entry = {
                'em_delta_pp': round(float(np.mean(em_d)) * 100, 2),
                'em_ci95_pp': paired_bootstrap_ci_pp(em_d, n_boot=10000),
                'em_wins': wins, 'em_losses': losses,
                'em_mcnemar_p': exact_two_sided_mcnemar_p(wins, losses),  # unrounded: Holm needs full precision
                'ac_delta_pp': round(float(np.mean(ac_d)) * 100, 2),
                'ac_ci95_pp': paired_bootstrap_ci_pp(ac_d, n_boot=10000),
                'ac_wins': ac_wins, 'ac_losses': ac_losses,
                'ac_mcnemar_p': exact_two_sided_mcnemar_p(ac_wins, ac_losses),  # unrounded
                'tok_delta_pct': round(float(np.mean(tok_d)) / float(np.mean(arm['tok'])) * 100, 2),
            }
            key = f'{ds}_{var}'
            report['comparisons'][key] = entry
            families['em'][key] = entry['em_mcnemar_p']
            families['ac5'][key] = entry['ac_mcnemar_p']
            families['tokens'][key] = two_sided_sign_flip_p(tok_d)

    report['holm_adjusted'] = {m: holm_adjust(p) for m, p in families.items()}
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()