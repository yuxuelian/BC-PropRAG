#!/usr/bin/env python3
"""Offline evaluator & paired statistical summary for seed=43 2x2 factorial experiments."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from runner_support import atomic, rows  # noqa: E402
from score_embedding_reuse_causal import (  # noqa: E402
    holm_adjust,
    mrqa_scores,
    paired_bootstrap_ci_pp,
    sign_flip_p_one_sided_decrease,
)
from score_matched_offline import answer_scores  # noqa: E402

SEED43_Q_ROOT = ROOT.parent / 'BG-HippoRAG2-code/experiment/sder-rag/shared/sample-audit-v1'
ORIG_ROOT = Path('/home/kaibo/old-2t/original_dataset')


def load_gold_map(dataset: str) -> dict[str, tuple[list[str], set[str]]]:
    """Return {qid: (gold_answers, gold_support_titles_norm)} offline only."""
    out: dict[str, tuple[list[str], set[str]]] = {}
    if dataset == 'hotpotqa':
        tbl = pq.read_table(ORIG_ROOT / 'hotpot_qa/distractor/validation-00000-of-00001.parquet')
        for r in tbl.to_pylist():
            sup_titles = {str(t).strip().lower() for t in r['supporting_facts']['title']}
            out[r['id']] = ([r['answer']], sup_titles)
    elif dataset == 'two_wiki':
        data = json.loads((ORIG_ROOT / '2wikimultihopqa/dev.json').read_text(encoding='utf8'))
        for r in data:
            sup_titles = {str(pair[0]).strip().lower() for pair in r['supporting_facts']}
            out[r['_id']] = ([r['answer']], sup_titles)
    elif dataset == 'musique':
        for line in (ORIG_ROOT / 'musique/musique_ans_v1.0_dev.jsonl').read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ans = [r['answer']] + list(r.get('answer_aliases', []))
            sup_titles = {str(p['title']).strip().lower() for p in r['paragraphs'] if p.get('is_supporting')}
            out[r['id']] = (ans, sup_titles)
    return out


def title_lower(ck: str) -> str:
    return ck.removeprefix('chunk-').split('\n', 1)[0].strip().lower()


def exact_two_sided_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, p)


def eval_arm(dataset: str, arm_dir: Path, qids: list[str], gold_map: dict) -> dict:
    ems, f1s, ers, acs = [], [], [], []
    emb_c, emb_t, llm_t, tot_t, lats = [], [], [], [], []
    changed = 0
    for qid in qids:
        rec = json.loads((arm_dir / 'items' / f'{qid}.json').read_text(encoding='utf8'))
        if rec.get('runtime_gold_access') != 'none' or rec.get('status') != 'success':
            raise ValueError(f'audit fail on {dataset}/{qid}')
        g_ans, g_titles = gold_map[qid]
        em, f1 = mrqa_scores(rec['answer'], g_ans)
        ems.append(em); f1s.append(f1)
        ctx_titles = {title_lower(k) for k in rec['qa_context_keys']}
        er = len(ctx_titles & g_titles) / len(g_titles) if g_titles else 0.0
        ac = float(g_titles <= ctx_titles) if g_titles else 0.0
        ers.append(er); acs.append(ac)
        emb_c.append(rec['cost']['embedding']['calls'])
        emb_t.append(rec['cost']['embedding']['input_tokens'])
        llm_t.append(rec['cost']['llm']['total_tokens'])
        tot_t.append(rec['cost']['total_tokens'])
        lats.append(rec['latency']['end_to_end_seconds'])
        changed += int(bool(rec.get('changed', False)))
    return {
        'n': len(qids),
        'em_vec': ems,
        'f1_vec': f1s,
        'er_vec': ers,
        'ac_vec': acs,
        'tot_t_vec': tot_t,
        'summary': {
            'em_pct': round(float(np.mean(ems)) * 100, 2),
            'f1_pct': round(float(np.mean(f1s)) * 100, 2),
            'er_pct': round(float(np.mean(ers)) * 100, 2),
            'ac_pct': round(float(np.mean(acs)) * 100, 2),
            'emb_calls_mean': round(float(np.mean(emb_c)), 3),
            'emb_tokens_mean': round(float(np.mean(emb_t)), 2),
            'llm_tokens_mean': round(float(np.mean(llm_t)), 2),
            'e2e_tokens_mean': round(float(np.mean(tot_t)), 2),
            'e2e_tokens_sum': int(sum(tot_t)),
            'latency_mean_sec': round(float(np.mean(lats)), 3),
            'latency_p95_sec': round(float(np.percentile(lats, 95)), 3),
            'changed_swaps': changed,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exp_root', type=Path)
    ap.add_argument('--stage', choices=('smoke-100', 'full'), default='full')
    args = ap.parse_args()

    root = args.exp_root.resolve()
    n = 100 if args.stage == 'smoke-100' else 1000
    report = {'split': 'seed43', 'stage': args.stage, 'datasets': {}}

    pvals = {pair: {} for pair in ('AB_vs_H0_em', 'AB_vs_A_em', 'B_vs_H0_em', 'A_vs_H0_tok', 'AB_vs_H0_tok')}

    for ds in ('hotpotqa', 'two_wiki', 'musique'):
        qids = [r['id'] for r in rows(SEED43_Q_ROOT / ds / 'seed43-archive.queries.jsonl')[:n]]
        gold_map = load_gold_map(ds)
        arms_data = {}
        for arm in ('H0', 'A', 'B', 'AB'):
            d = root / ds / arm / args.stage
            if d.exists():
                arms_data[arm] = eval_arm(ds, d, qids, gold_map)

        ds_out = {'arms': {a: arms_data[a]['summary'] for a in arms_data}, 'paired': {}}
        for lhs, rhs in (('A', 'H0'), ('B', 'H0'), ('AB', 'H0'), ('AB', 'A')):
            if lhs in arms_data and rhs in arms_data:
                da, db = arms_data[lhs], arms_data[rhs]
                em_d = [x - y for x, y in zip(da['em_vec'], db['em_vec'])]
                ac_d = [x - y for x, y in zip(da['ac_vec'], db['ac_vec'])]
                tok_d = [x - y for x, y in zip(da['tot_t_vec'], db['tot_t_vec'])]
                wins = sum(1 for x in em_d if x > 0)
                losses = sum(1 for x in em_d if x < 0)
                p_em = exact_two_sided_mcnemar_p(wins, losses)
                p_tok = sign_flip_p_one_sided_decrease(tok_d, n_perm=50000)
                key = f'{lhs}_vs_{rhs}'
                ds_out['paired'][key] = {
                    'em_delta_pp': round(float(np.mean(em_d)) * 100, 2),
                    'em_ci95_pp': paired_bootstrap_ci_pp(em_d, n_boot=10000),
                    'em_wins': wins,
                    'em_losses': losses,
                    'em_mcnemar_p': round(p_em, 6),
                    'ac_delta_pp': round(float(np.mean(ac_d)) * 100, 2),
                    'tok_saving_pct': round((1.0 - sum(da['tot_t_vec']) / sum(db['tot_t_vec'])) * 100, 2),
                    'tok_decrease_p': p_tok,
                }
                if f'{key}_em' in pvals:
                    pvals[f'{key}_em'][ds] = p_em
                if f'{key}_tok' in pvals:
                    pvals[f'{key}_tok'][ds] = p_tok
        report['datasets'][ds] = ds_out

    report['holm_adjusted'] = {k: holm_adjust(v) for k, v in pvals.items() if len(v) == 3}
    atomic(root / f'seed43-{args.stage}-summary.json', report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
