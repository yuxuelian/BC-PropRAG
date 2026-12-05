#!/usr/bin/env python3
"""Run P1-2 Module B parameter sensitivity (W=10, 40; protect_rank r=1, 2) and Oracle-Budget on seed=43."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import TOKENIZER, has_phrase, norm_t, title_of  # noqa: E402
from run_seed43_all_review_fixes import build_prompt, call_reader_exact, make_rpc  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, seed43_queries  # noqa: E402
from score_seed43_experiment import load_gold_map, mrqa_scores, title_lower  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
OUT_ROOT = ROOT / 'experiment/experiment_results/seed43-p1-sensitivity'


def propose_param_swap(
    ranking: list[str],
    question: str,
    paths: list[dict],
    sources: dict[str, set[str]],
    budget: int = 5,
    win_len: int = 20,
    protect_r: int = 3,
) -> tuple[str | None, list[int]]:
    ctx = ranking[:budget]
    pool = ranking[budget:]
    if not pool:
        return None, []
    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    ctx_title_set = set(ctx_titles)
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])

    addition = None
    for p in pool[:win_len]:
        t = norm_t(title_of(p))
        if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
            addition = p
            break
    if addition is None:
        for p in pool[:win_len]:
            t = norm_t(title_of(p))
            if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                addition = p
                break
    if addition is None:
        return None, []

    ctx_set = set(ctx)
    sole: set[str] = set()
    for path in paths[:5]:
        for pk in path.get('proposition_keys', []):
            carriers = ctx_set & sources.get(pk, set())
            if len(carriers) == 1:
                sole.update(carriers)

    victims = []
    for i in range(budget - 1, protect_r - 1, -1):
        ck = ctx[i]
        t = ctx_titles[i]
        if ck in sole:
            continue
        if len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        victims.append(i)
    return addition, victims


def main() -> None:
    rpc = make_rpc()
    # Wait for local endpoints to be ready
    for _ in range(60):
        try:
            rpc(f'{TOKENIZER}/tokenize', {'prompt': 'hi'})
            break
        except Exception:
            time.sleep(2)

    summary = {}
    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        gold_map = load_gold_map(ds)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        a_dir = BASE_2X2_ROOT / ds / 'A/full/items'
        ab_dir = BASE_2X2_ROOT / ds / 'AB/full/items'
        a_recs = {it['id']: json.loads((a_dir / f"{it['id']}.json").read_text()) for it in items}
        ab_recs = {it['id']: json.loads((ab_dir / f"{it['id']}.json").read_text()) for it in items}

        # 1. Exact Oracle-Budget (offline diagnostic only)
        def check_oracle_budget(it):
            qid = it['id']
            g_t = gold_map[qid][1]
            ar = a_recs[qid]
            rnk = ar['retrieved_passage_keys']
            ctx = rnk[:5]
            t5 = {title_lower(k) for k in ctx}
            miss = g_t - t5
            if not miss:
                return 1
            if len(miss) != 1:
                return 0
            miss_t = next(iter(miss))
            cands = [p for p in rnk[5:25] if title_lower(p) == miss_t]
            if not cands:
                return 0
            q_norm = norm_t(ar['question'])
            top1_body = norm_t(ctx[0].removeprefix('chunk-'))
            ctx_set = set(ctx)
            sole = set()
            for path in ar.get('retrieval', {}).get('paths', [])[:5]:
                for pk in path.get('proposition_keys', []):
                    c = ctx_set & sources.get(pk, set())
                    if len(c) == 1:
                        sole.update(c)
            victims = [
                i for i in range(4, 2, -1)
                if title_lower(ctx[i]) not in g_t
                and ctx[i] not in sole
                and not (len(norm_t(title_of(ctx[i]))) >= 4 and (has_phrase(q_norm, norm_t(title_of(ctx[i]))) or has_phrase(top1_body, norm_t(title_of(ctx[i])))))
            ]
            if not victims:
                return 0
            base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(ar['question'], ctx)})['count'])
            for add in cands:
                for v in victims:
                    cand_ctx = list(ctx)
                    cand_ctx[v] = add
                    cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(ar['question'], cand_ctx)})['count'])
                    if cand_tok <= base_tok:
                        return 1
            return 0

        with ThreadPoolExecutor(max_workers=10) as ex:
            ob_flags = list(ex.map(check_oracle_budget, items))
        ob_pct = round(sum(ob_flags) / 10.0, 2)
        summary[ds] = {'oracle_budget_pct': ob_pct, 'variants': {}}
        print(f'\n=== {ds} | Oracle-Budget = {ob_pct:.2f}% ===', flush=True)

        # 2. Module B parameter sensitivity: W=10, W=40, r=1, r=2
        configs = [
            ('W10_r3', 10, 3),
            ('W40_r3', 40, 3),
            ('W20_r1', 20, 1),
            ('W20_r2', 20, 2),
        ]
        for name, w_len, p_r in configs:
            out_dir = OUT_ROOT / ds / name / 'full/items'
            out_dir.mkdir(parents=True, exist_ok=True)

            def work_var(it):
                qid = it['id']
                out_p = out_dir / f'{qid}.json'
                if out_p.exists():
                    return json.loads(out_p.read_text())
                ar = a_recs[qid]
                abr = ab_recs[qid]
                rnk = ar['retrieved_passage_keys']
                paths = ar.get('retrieval', {}).get('paths', [])
                base_ctx = rnk[:5]
                add, victims = propose_param_swap(rnk, it['question'], paths, sources, 5, w_len, p_r)
                new_ctx = list(base_ctx)
                swapped = False
                if add is not None and victims:
                    base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], base_ctx)})['count'])
                    for v in victims:
                        cand_ctx = list(base_ctx)
                        cand_ctx[v] = add
                        cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], cand_ctx)})['count'])
                        if cand_tok <= base_tok:
                            new_ctx = cand_ctx
                            swapped = True
                            break
                if new_ctx == ar['qa_context_keys']:
                    rec = dict(ar); rec['changed'] = False
                    atomic(out_p, rec); return rec
                if new_ctx == abr['qa_context_keys']:
                    rec = dict(abr); rec['changed'] = True
                    atomic(out_p, rec); return rec
                ans, u, dt = call_reader_exact(rpc, it['question'], new_ctx)
                emb_c = ar['cost']['embedding']
                rec = {
                    'id': qid, 'question': it['question'], 'answer': ans,
                    'qa_context_keys': new_ctx, 'changed': swapped, 'status': 'success',
                    'runtime_gold_access': 'none',
                    'cost': {'embedding': emb_c, 'llm': u, 'total_tokens': int(emb_c['input_tokens']) + int(u['total_tokens'])},
                }
                atomic(out_p, rec); return rec

            with ThreadPoolExecutor(max_workers=10) as ex:
                recs = list(ex.map(work_var, items))
            ems, acs, toks, sw = [], [], [], 0
            for rec in recs:
                g_ans, g_t = gold_map[rec['id']]
                ems.append(mrqa_scores(rec['answer'], g_ans)[0])
                acs.append(float(g_t <= {title_lower(k) for k in rec['qa_context_keys']}))
                toks.append(rec['cost']['total_tokens'])
                sw += int(bool(rec.get('changed', False)))
            vres = {
                'em_pct': round(float(np.mean(ems))*100, 2),
                'ac_pct': round(float(np.mean(acs))*100, 2),
                'e2e_tokens_mean': round(float(np.mean(toks)), 2),
                'swaps': sw,
            }
            summary[ds]['variants'][name] = vres
            print(f'  {name:8s}: EM={vres["em_pct"]:5.2f} AC@5={vres["ac_pct"]:5.2f} E2E={vres["e2e_tokens_mean"]:7.2f} Sw={sw}', flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / 'seed43-p1-sensitivity-summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
