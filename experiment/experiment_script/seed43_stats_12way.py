#!/usr/bin/env python3
"""Complete reproducible paired statistical audit for Table 2 (all 24 rows)
and Section 5.2 2x2 factorial interaction effects on seed=43.

 families & protocol (matching manuscript Section 4.4 verbatim):
   1. Core 2x2 comparisons: {A vs H0, B vs H0, AB vs H0, AB vs A}, each adjusted
      across the 3 datasets via Holm step-down (family size = 3).
   2. Constrained MMR family: AB vs {MMR(0.5), MMR(0.7), Slot-MMR(0.5), Slot-MMR(0.7)}
      across the 3 datasets, jointly adjusted via Holm step-down (family size = 12)
      separately for EM, paragraph-level AC@5, and end-to-end tokens.

 Random seed = 43 for both paired bootstrap CIs (n_boot = 10000, uncorrected 95%)
 and two-sided paired sign-flip permutation tests on tokens (R = 50000).
 Two-sided exact McNemar test is deterministic.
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
# Support running either from BG-PropRAG-sage/scripts or BG-PropRAG-code/experiment/experiment_script
if (HERE.parents[1] / 'BG-PropRAG-code').exists():
    CODE_ROOT = HERE.parents[1] / 'BG-PropRAG-code'
else:
    CODE_ROOT = HERE.parents[1]
EXP_SCRIPT = CODE_ROOT / 'experiment' / 'experiment_script'
sys.path.insert(0, str(EXP_SCRIPT))
sys.path.insert(0, str(CODE_ROOT))

from score_embedding_reuse_causal import holm_adjust, mrqa_scores  # noqa: E402

RES_ROOT = CODE_ROOT / 'experiment' / 'experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2' / '3128f9d-20261204'
R2_FIXES = RES_ROOT / 'seed43-r2-fixes'
FINAL_AUDIT = RES_ROOT / 'seed43-final-audit'
SEED43_Q_ROOT = CODE_ROOT.parent / 'BG-HippoRAG2-code' / 'experiment' / 'sder-rag' / 'shared' / 'sample-audit-v1'
ORIG_ROOT = Path('/home/kaibo/old-2t/original_dataset')
IDX_ROOT = CODE_ROOT / 'experiment' / 'shared' / '02_indexs_seed43'

DATASETS = ('hotpotqa', 'two_wiki', 'musique')
ARMS = {
    'H0': (BASE_2X2, 'H0'),
    'A': (BASE_2X2, 'A'),
    'B': (BASE_2X2, 'B'),
    'AB': (BASE_2X2, 'AB'),
    'MMR_05': (R2_FIXES, 'A_BudgetedMMR_05'),
    'MMR_07': (R2_FIXES, 'A_BudgetedMMR_07'),
    'SlotMMR_05': (FINAL_AUDIT, 'SlotMMR_05'),
    'SlotMMR_07': (FINAL_AUDIT, 'SlotMMR_07'),
}
CORE_PAIRS = (('A', 'H0'), ('B', 'H0'), ('AB', 'H0'), ('AB', 'A'))
MMR_PAIRS = (('AB', 'MMR_05'), ('AB', 'MMR_07'), ('AB', 'SlotMMR_05'), ('AB', 'SlotMMR_07'))


def norm_para(title: str, body: str) -> str:
    return hashlib.sha256(re.sub(r'\s+', '', f'{title}{body}'.lower()).encode('utf8')).hexdigest()[:16]


def key_to_para_id(ck: str) -> str:
    raw = ck.removeprefix('chunk-')
    t, b = raw.split('\n', 1) if '\n' in raw else (raw, '')
    return norm_para(t, b)


def load_gold_para_and_ans(ds: str, corpus_pids: set[str]) -> dict[str, tuple[list[str], set[str]]]:
    import pyarrow.parquet as pq
    out: dict[str, tuple[list[str], set[str]]] = {}
    if ds == 'hotpotqa':
        for r in pq.read_table(ORIG_ROOT / 'hotpot_qa/distractor/validation-00000-of-00001.parquet').to_pylist():
            sup_t = set(r['supporting_facts']['title'])
            t_b = {t: ' '.join(s) for t, s in zip(r['context']['title'], r['context']['sentences'])}
            out[r['id']] = ([r['answer']], {norm_para(t, t_b[t]) for t in sup_t if t in t_b})
    elif ds == 'two_wiki':
        for r in json.loads((ORIG_ROOT / '2wikimultihopqa/dev.json').read_text(encoding='utf8')):
            sup_t = {p[0] for p in r['supporting_facts']}
            g_p: set[str] = set()
            for st in sup_t:
                cands = [norm_para(c[0], ' '.join(c[1])) for c in r['context'] if c[0] == st]
                in_c = [pid for pid in cands if pid in corpus_pids]
                g_p.add(in_c[0] if in_c else cands[0])
            out[r['_id']] = ([r['answer']], g_p)
    elif ds == 'musique':
        for line in (ORIG_ROOT / 'musique/musique_ans_v1.0_dev.jsonl').read_text(encoding='utf8').splitlines():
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
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def paired_bootstrap_ci(diffs: list[float], scale: float = 100.0, n_boot: int = 10000, seed: int = 43) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64) * scale
    if np.all(arr == arr[0]):
        v = round(float(arr[0]), 2)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def two_sided_sign_flip_p(diffs: list[float], n_perm: int = 50000, seed: int = 43) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    obs = abs(float(arr.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(arr)))
    perm_means = (signs * arr).mean(axis=1)
    exceed = int(np.sum(np.abs(perm_means) >= obs - 1e-12))
    return (exceed + 1) / (n_perm + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=HERE / 'seed43-12way-summary.json')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=43)
    args = ap.parse_args()

    cache: dict[str, dict[str, dict[str, list[float]]]] = {ds: {} for ds in DATASETS}
    for ds in DATASETS:
        qpath = SEED43_Q_ROOT / ds / 'seed43-archive.queries.jsonl'
        qids = [json.loads(x)['id'] for x in qpath.read_text(encoding='utf8').splitlines() if x.strip()][:args.n]
        docs = json.loads((IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text(encoding='utf8'))['docs']
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)
        em_memo: dict[tuple[str, str], float] = {}
        for arm_name, (root, folder) in ARMS.items():
            ems, acs, toks = [], [], []
            items_dir = root / ds / folder / 'full' / 'items'
            for qid in qids:
                rec = json.loads((items_dir / f'{qid}.json').read_text(encoding='utf8'))
                if rec.get('runtime_gold_access') != 'none' or rec.get('status') != 'success':
                    raise ValueError(f'audit fail on {ds}/{arm_name}/{qid}')
                g_ans, g_pids = gold_map[qid]
                ans = rec['answer']
                if (qid, ans) not in em_memo:
                    em_memo[(qid, ans)] = mrqa_scores(ans, g_ans)[0]
                ems.append(em_memo[(qid, ans)])
                ctx_pids = {key_to_para_id(k) for k in rec['qa_context_keys']}
                acs.append(float(g_pids <= ctx_pids) if g_pids else 0.0)
                toks.append(float(rec['cost']['total_tokens']))
            cache[ds][arm_name] = {'em': ems, 'ac': acs, 'tok': toks}

    report: dict = {
        'split': 'seed43',
        'rng_seed': args.seed,
        'n_boot': 10000,
        'n_perm': 50000,
        'core_comparisons': {},
        'mmr_comparisons': {},
        'factorial_interaction': {},
    }

    # 1. Core 2x2 families (size 3 across datasets for each pair)
    for lhs, rhs in CORE_PAIRS:
        pkey = f'{lhs}_vs_{rhs}'
        raw_em, raw_ac, raw_tk = {}, {}, {}
        per_ds = {}
        for ds in DATASETS:
            x, y = cache[ds][lhs], cache[ds][rhs]
            ed = [a - b for a, b in zip(x['em'], y['em'])]
            ad = [a - b for a, b in zip(x['ac'], y['ac'])]
            td = [a - b for a, b in zip(x['tok'], y['tok'])]
            ew, el = sum(v > 0 for v in ed), sum(v < 0 for v in ed)
            aw, al = sum(v > 0 for v in ad), sum(v < 0 for v in ad)
            raw_em[ds] = exact_two_sided_mcnemar_p(ew, el)
            raw_ac[ds] = exact_two_sided_mcnemar_p(aw, al)
            raw_tk[ds] = two_sided_sign_flip_p(td, 50000, args.seed)
            per_ds[ds] = {
                'em_delta_pp': round(float(np.mean(ed)) * 100, 2),
                'em_ci95_pp': paired_bootstrap_ci(ed, 100.0, 10000, args.seed),
                'em_wins': ew, 'em_losses': el,
                'em_mcnemar_p': raw_em[ds],
                'ac_delta_pp': round(float(np.mean(ad)) * 100, 2),
                'ac_ci95_pp': paired_bootstrap_ci(ad, 100.0, 10000, args.seed),
                'ac_wins': aw, 'ac_losses': al,
                'ac_mcnemar_p': raw_ac[ds],
                'tok_delta_pct': round(float(np.mean(td)) / float(np.mean(y['tok'])) * 100, 2),
                'tok_perm_p': raw_tk[ds],
            }
        hem, hac, htk = holm_adjust(raw_em), holm_adjust(raw_ac), holm_adjust(raw_tk)
        for ds in DATASETS:
            per_ds[ds]['holm_p'] = {'em': hem[ds], 'ac5': hac[ds], 'tokens': htk[ds]}
        report['core_comparisons'][pkey] = per_ds

    # 2. 12-way constrained MMR family (4 variants x 3 datasets = 12)
    mmr_raw = {'em': {}, 'ac5': {}, 'tokens': {}}
    for ds in DATASETS:
        for lhs, rhs in MMR_PAIRS:
            k = f'{ds}_{rhs}'
            x, y = cache[ds][lhs], cache[ds][rhs]
            ed = [a - b for a, b in zip(x['em'], y['em'])]
            ad = [a - b for a, b in zip(x['ac'], y['ac'])]
            td = [a - b for a, b in zip(x['tok'], y['tok'])]
            ew, el = sum(v > 0 for v in ed), sum(v < 0 for v in ed)
            aw, al = sum(v > 0 for v in ad), sum(v < 0 for v in ad)
            pe = exact_two_sided_mcnemar_p(ew, el)
            pa = exact_two_sided_mcnemar_p(aw, al)
            pt = two_sided_sign_flip_p(td, 50000, args.seed)
            mmr_raw['em'][k] = pe
            mmr_raw['ac5'][k] = pa
            mmr_raw['tokens'][k] = pt
            report['mmr_comparisons'][k] = {
                'em_delta_pp': round(float(np.mean(ed)) * 100, 2),
                'em_ci95_pp': paired_bootstrap_ci(ed, 100.0, 10000, args.seed),
                'em_wins': ew, 'em_losses': el, 'em_mcnemar_p': pe,
                'ac_delta_pp': round(float(np.mean(ad)) * 100, 2),
                'ac_ci95_pp': paired_bootstrap_ci(ad, 100.0, 10000, args.seed),
                'ac_wins': aw, 'ac_losses': al, 'ac_mcnemar_p': pa,
                'tok_delta_pct': round(float(np.mean(td)) / float(np.mean(y['tok'])) * 100, 2),
                'tok_perm_p': pt,
            }
    mmr_holm = {m: holm_adjust(v) for m, v in mmr_raw.items()}
    for k in report['mmr_comparisons']:
        report['mmr_comparisons'][k]['holm_p'] = {m: mmr_holm[m][k] for m in ('em', 'ac5', 'tokens')}

    # 3. 2x2 Factorial Interaction I_AB = Y_AB - Y_A - Y_B + Y_H0
    for ds in DATASETS:
        ab, a, b, h0 = cache[ds]['AB'], cache[ds]['A'], cache[ds]['B'], cache[ds]['H0']
        ie = [ab['em'][i] - a['em'][i] - b['em'][i] + h0['em'][i] for i in range(args.n)]
        ia = [ab['ac'][i] - a['ac'][i] - b['ac'][i] + h0['ac'][i] for i in range(args.n)]
        it = [ab['tok'][i] - a['tok'][i] - b['tok'][i] + h0['tok'][i] for i in range(args.n)]
        report['factorial_interaction'][ds] = {
            'em_pp': round(float(np.mean(ie)) * 100, 2),
            'em_ci95_pp': paired_bootstrap_ci(ie, 100.0, 10000, args.seed),
            'ac5_pp': round(float(np.mean(ia)) * 100, 2),
            'ac5_ci95_pp': paired_bootstrap_ci(ia, 100.0, 10000, args.seed),
            'tok': round(float(np.mean(it)), 2),
            'tok_ci95': paired_bootstrap_ci(it, 1.0, 10000, args.seed),
        }

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print(f'Saved full reproducible report to {args.out}')


if __name__ == '__main__':
    main()
