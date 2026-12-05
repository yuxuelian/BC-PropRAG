#!/usr/bin/env python3
"""Run Round-5 P1-1 independent protection ablations on seed=43:
1. B_no_sole_only:   disable ONLY sole-path-carrier protection U(P_q, C_0), keeping anchor protection A(q, p_1) ON.
2. B_no_anchor_prot: disable ONLY existing anchor protection A(q, p_1), keeping sole-path-carrier protection U(P_q, C_0) ON.
(Note: B_no_unique in seed43-review-fixes disabled BOTH U(P_q, C_0) and A(q, p_1) jointly.)

Gold is never accessed at runtime (runtime_gold_access='none').
"""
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
from replay_embedding_reuse_causal import LLM_BASE  # noqa: E402
from run_seed43_all_review_fixes import build_prompt, call_reader_exact, make_rpc  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, seed43_queries  # noqa: E402
from run_seed43_final_audit import key_to_para_id, load_gold_para_and_ans, norm_para  # noqa: E402
from score_seed43_experiment import mrqa_scores  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
FIX_ROOT = ROOT / 'experiment/experiment_results/seed43-review-fixes'
OUT_ROOT = ROOT / 'experiment/experiment_results/seed43-r5-protection-split'


def propose_split_swap(
    ranking: list[str],
    question: str,
    paths: list[dict],
    sources: dict[str, set[str]],
    *,
    budget: int = 5,
    protect_sole: bool = True,
    protect_anchor: bool = True,
) -> tuple[str | None, list[int]]:
    ctx = ranking[:budget]
    pool = ranking[budget:]
    if budget < 4 or not pool:
        return None, []
    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    ctx_title_set = set(ctx_titles)
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])

    addition = None
    for p in pool:
        t = norm_t(title_of(p))
        if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
            addition = p
            break
    if addition is None:
        for p in pool[:20]:
            t = norm_t(title_of(p))
            if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                addition = p
                break
    if addition is None:
        return None, []

    ctx_set = set(ctx)
    sole: set[str] = set()
    if protect_sole:
        for path in paths[:5]:
            for pk in path.get('proposition_keys', []):
                c = ctx_set & sources.get(pk, set())
                if len(c) == 1:
                    sole.update(c)

    victims = []
    for i in range(budget - 1, 2, -1):
        if protect_sole and ctx[i] in sole:
            continue
        t = ctx_titles[i]
        if protect_anchor and len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        victims.append(i)
    return addition, victims


def main() -> None:
    rpc = make_rpc()
    for _ in range(90):
        try:
            rpc(f'{TOKENIZER}/tokenize', {'prompt': 'hi'})
            rpc(f'{LLM_BASE}/models')
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError('endpoints did not come up in time')

    arms_cfg = {
        'B_no_sole_only': dict(protect_sole=False, protect_anchor=True),
        'B_no_anchor_prot': dict(protect_sole=True, protect_anchor=False),
    }

    new_calls = 0
    reused_calls = 0
    summary = {}

    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        a_dir = BASE_2X2_ROOT / ds / 'A/full/items'
        ab_dir = BASE_2X2_ROOT / ds / 'AB/full/items'
        bnou_dir = FIX_ROOT / ds / 'B_no_unique/full/items'
        a_recs = {it['id']: json.loads((a_dir / f"{it['id']}.json").read_text()) for it in items}
        ab_recs = {it['id']: json.loads((ab_dir / f"{it['id']}.json").read_text()) for it in items}
        bnou_recs = {it['id']: json.loads((bnou_dir / f"{it['id']}.json").read_text()) for it in items}

        summary[ds] = {}
        for arm, cfg in arms_cfg.items():
            out_dir = OUT_ROOT / ds / arm / 'full/items'
            out_dir.mkdir(parents=True, exist_ok=True)

            def work(it):
                nonlocal new_calls, reused_calls
                qid = it['id']
                out_p = out_dir / f'{qid}.json'
                if out_p.exists():
                    reused_calls += 1
                    return json.loads(out_p.read_text())
                ar = a_recs[qid]
                abr = ab_recs[qid]
                bnr = bnou_recs[qid]
                rnk = ar['retrieved_passage_keys']
                paths = ar.get('retrieval', {}).get('paths', [])
                base_ctx = rnk[:5]
                add, victims = propose_split_swap(
                    rnk, it['question'], paths, sources, budget=5,
                    protect_sole=cfg['protect_sole'], protect_anchor=cfg['protect_anchor'],
                )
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
                for ref in (ar, abr, bnr):
                    if new_ctx == ref['qa_context_keys']:
                        rec = dict(ref)
                        rec['changed'] = swapped
                        atomic(out_p, rec)
                        reused_calls += 1
                        return rec
                ans, u, dt = call_reader_exact(rpc, it['question'], new_ctx)
                new_calls += 1
                emb_c = ar['cost']['embedding']
                rec = {
                    'id': qid, 'question': it['question'], 'answer': ans,
                    'retrieved_passage_keys': rnk, 'qa_context_keys': new_ctx,
                    'changed': swapped, 'status': 'success', 'runtime_gold_access': 'none',
                    'cost': {'embedding': emb_c, 'llm': u, 'total_tokens': int(emb_c['input_tokens']) + int(u['total_tokens'])},
                    'latency': {'end_to_end_seconds': ar['latency']['end_to_end_seconds'], 'llm_seconds': dt},
                }
                atomic(out_p, rec)
                return rec

            # Gate smoke-1 first on first dataset
            if ds == 'hotpotqa':
                _ = work(items[0])
            with ThreadPoolExecutor(max_workers=10) as ex:
                recs = list(ex.map(work, items))

            # Offline audit (after all inference for this arm finishes)
            ems, acs, toks = [], [], []
            swaps = w2r = r2w = gold_lost = sole_evicted = anch_evicted = 0
            for rec in recs:
                qid = rec['id']
                g_ans, g_p = gold_map[qid]
                ar = a_recs[qid]
                em_a = mrqa_scores(ar['answer'], g_ans)[0]
                em_x = mrqa_scores(rec['answer'], g_ans)[0]
                ems.append(em_x)
                p_new = {key_to_para_id(k) for k in rec['qa_context_keys']}
                p_old = {key_to_para_id(k) for k in ar['qa_context_keys']}
                acs.append(int(g_p <= p_new))
                toks.append(rec['cost']['total_tokens'])
                if rec['qa_context_keys'] != ar['qa_context_keys']:
                    swaps += 1
                    if em_a == 0 and em_x == 1:
                        w2r += 1
                    elif em_a == 1 and em_x == 0:
                        r2w += 1
                    gold_lost += len((g_p & p_old) - p_new)
                    # Check if evicted key was sole carrier or anchor
                    evicted = (set(ar['qa_context_keys']) - set(rec['qa_context_keys']))
                    ctx_set = set(ar['qa_context_keys'])
                    sole = set()
                    for path in ar.get('retrieval', {}).get('paths', [])[:5]:
                        for pk in path.get('proposition_keys', []):
                            c = ctx_set & sources.get(pk, set())
                            if len(c) == 1:
                                sole.update(c)
                    if evicted & sole:
                        sole_evicted += 1
                    q_norm = norm_t(ar['question'])
                    top1_body = norm_t(ar['qa_context_keys'][0].removeprefix('chunk-'))
                    for ek in evicted:
                        et = norm_t(title_of(ek))
                        if len(et) >= 4 and (has_phrase(q_norm, et) or has_phrase(top1_body, et)):
                            anch_evicted += 1

            summary[ds][arm] = {
                'em_pct': round(float(np.mean(ems)) * 100, 2),
                'ac_pct': round(float(np.mean(acs)) * 100, 2),
                'e2e_tokens_mean': round(float(np.mean(toks)), 2),
                'swaps': swaps,
                'w2r': w2r,
                'r2w': r2w,
                'gold_lost': gold_lost,
                'sole_evicted': sole_evicted,
                'anch_evicted': anch_evicted,
            }
            print(f'{ds:10s} | {arm:16s} | EM={summary[ds][arm]["em_pct"]:5.2f} AC={summary[ds][arm]["ac_pct"]:5.2f} '
                  f'Tok={summary[ds][arm]["e2e_tokens_mean"]:7.2f} Sw={swaps} +{w2r}/-{r2w} '
                  f'GoldLost={gold_lost} SoleEv={sole_evicted} AnchEv={anch_evicted}', flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Done! new_llm_calls={new_calls}, reused={reused_calls}')


if __name__ == '__main__':
    main()
