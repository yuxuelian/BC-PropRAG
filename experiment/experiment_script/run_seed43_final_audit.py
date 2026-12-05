#!/usr/bin/env python3
"""Run final audit experiments on seed=43:
1. Exact nested paragraph-level Oracle chain (Oracle@50 >= Oracle-Swap >= Oracle-Prot >= Oracle-Bud >= AB)
2. Standalone Module B online selection latency T_selection (ms)
3. Slot-aware A+Budgeted-MMR (S_MMR(p, i) excluding evicted p_i, lambda=0.5 & 0.7)
4. DenseRAG + Anchor Swap (testing Module B without proposition-path carrier protection on DenseRAG)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import TOKENIZER, has_phrase, norm_t, title_of  # noqa: E402
from run_seed43_all_review_fixes import build_prompt, call_reader_exact, make_rpc  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, load_seed43_rag, seed43_queries  # noqa: E402
from score_seed43_experiment import mrqa_scores  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

BASE_2X2_ROOT = ROOT / 'experiment/experiment_results/seed43-2x2/3128f9d-20261204'
FIX_ROOT = ROOT / 'experiment/experiment_results/seed43-review-fixes'
ORIG_ROOT = Path('/home/kaibo/old-2t/original_dataset')
OUT_ROOT = ROOT / 'experiment/experiment_results/seed43-final-audit'


def norm_para(title: str, body: str) -> str:
    return hashlib.sha256(re.sub(r'\s+', '', f'{title}{body}'.lower()).encode('utf8')).hexdigest()[:16]


def key_to_para_id(ck: str) -> str:
    raw = ck.removeprefix('chunk-')
    t, b = raw.split('\n', 1) if '\n' in raw else (raw, '')
    return norm_para(t, b)


def load_gold_para_and_ans(ds: str, corpus_pids: set[str]):
    out = {}
    if ds == 'hotpotqa':
        for r in pq.read_table(ORIG_ROOT / 'hotpot_qa/distractor/validation-00000-of-00001.parquet').to_pylist():
            sup_t = set(r['supporting_facts']['title'])
            t_b = {t: ' '.join(s) for t, s in zip(r['context']['title'], r['context']['sentences'])}
            out[r['id']] = ([r['answer']], {norm_para(t, t_b[t]) for t in sup_t if t in t_b})
    elif ds == 'two_wiki':
        for r in json.loads((ORIG_ROOT / '2wikimultihopqa/dev.json').read_text()):
            sup_t = {p[0] for p in r['supporting_facts']}
            g_p = set()
            for st in sup_t:
                cands = [norm_para(c[0], ' '.join(c[1])) for c in r['context'] if c[0] == st]
                in_c = [pid for pid in cands if pid in corpus_pids]
                g_p.add(in_c[0] if in_c else cands[0])
            out[r['_id']] = ([r['answer']], g_p)
    elif ds == 'musique':
        for l in (ORIG_ROOT / 'musique/musique_ans_v1.0_dev.jsonl').read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            ans = [r['answer']] + list(r.get('answer_aliases', []))
            g_p = {norm_para(p['title'], p['paragraph_text']) for p in r['paragraphs'] if p.get('is_supporting')}
            out[r['id']] = (ans, g_p)
    return out


def get_victims(ctx: list[str], question: str, paths: list[dict], sources: dict[str, set[str]], use_unique: bool = True) -> list[int]:
    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    ctx_set = set(ctx)
    sole: set[str] = set()
    if use_unique:
        for path in paths[:5]:
            for pk in path.get('proposition_keys', []):
                c = ctx_set & sources.get(pk, set())
                if len(c) == 1:
                    sole.update(c)
    victims = []
    for i in range(len(ctx) - 1, 2, -1):
        if use_unique and ctx[i] in sole:
            continue
        t = ctx_titles[i]
        if len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        victims.append(i)
    return victims


def main() -> None:
    rpc = make_rpc()
    for _ in range(60):
        try:
            rpc(f'{TOKENIZER}/tokenize', {'prompt': 'hi'})
            break
        except Exception:
            time.sleep(2)

    summary = {}
    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        rag = load_seed43_rag(ds)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        a_dir = BASE_2X2_ROOT / ds / 'A/full/items'
        ab_dir = BASE_2X2_ROOT / ds / 'AB/full/items'
        dense_dir = FIX_ROOT / ds / 'DenseRAG/full/items'
        a_recs = {it['id']: json.loads((a_dir / f"{it['id']}.json").read_text()) for it in items}
        ab_recs = {it['id']: json.loads((ab_dir / f"{it['id']}.json").read_text()) for it in items}
        dense_recs = {it['id']: json.loads((dense_dir / f"{it['id']}.json").read_text()) for it in items}

        # 1. Measure standalone Module B online selection time T_selection across 1000 items
        sel_times = []
        for it in items:
            qid = it['id']
            ar = a_recs[qid]
            rnk = ar['retrieved_passage_keys']
            paths = ar.get('retrieval', {}).get('paths', [])
            t0 = time.perf_counter()
            ctx = rnk[:5]
            q_norm = norm_t(it['question'])
            ctx_title_set = {norm_t(title_of(c)) for c in ctx}
            top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])
            add = None
            for p in rnk[5:25]:
                t = norm_t(title_of(p))
                if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
                    add = p; break
            if add is None:
                for p in rnk[5:25]:
                    t = norm_t(title_of(p))
                    if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                        add = p; break
            if add is not None:
                victims = get_victims(ctx, it['question'], paths, sources, True)
                if victims:
                    base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], ctx)})['count'])
                    for v in victims:
                        cand_ctx = list(ctx); cand_ctx[v] = add
                        cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], cand_ctx)})['count'])
                        if cand_tok <= base_tok:
                            break
            sel_times.append(time.perf_counter() - t0)

        # 2. Exact nested paragraph-level Oracle chain on F_1(C_0)
        def eval_oracle_one(it):
            qid = it['id']
            g_p = gold_map[qid][1]
            ar = a_recs[qid]
            rnk = ar['retrieved_passage_keys']
            ctx = rnk[:5]
            win = rnk[5:25]
            p50 = {key_to_para_id(k) for k in rnk[:50]}
            p_ctx = [key_to_para_id(k) for k in ctx]
            if not (g_p <= p50):
                return (0, 0, 0, 0)
            # Already covered in C_0 -> all tiers = 1 (since C_0 in F_1(C_0))
            if g_p <= set(p_ctx):
                return (1, 1, 1, 1)
            # Otherwise check F_1(C_0): all (i in 0..4, p in win)
            swap_ok = False
            for p in win:
                pid = key_to_para_id(p)
                if pid not in g_p:
                    continue
                for i in range(5):
                    cand_set = set(p_ctx[:i] + p_ctx[i+1:]) | {pid}
                    if g_p <= cand_set:
                        swap_ok = True
                        break
                if swap_ok:
                    break
            if not swap_ok:
                return (1, 0, 0, 0)
            # Check Oracle-Prot: i in V
            victims = get_victims(ctx, it['question'], ar.get('retrieval', {}).get('paths', []), sources, True)
            prot_pairs = []
            for p in win:
                pid = key_to_para_id(p)
                if pid not in g_p:
                    continue
                for i in victims:
                    cand_set = set(p_ctx[:i] + p_ctx[i+1:]) | {pid}
                    if g_p <= cand_set:
                        prot_pairs.append((p, i))
            if not prot_pairs:
                return (1, 1, 0, 0)
            # Check Oracle-Bud: tau(Prompt(q, C')) <= tau(Prompt(q, C_0))
            base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], ctx)})['count'])
            for p, i in prot_pairs:
                cand_ctx = list(ctx); cand_ctx[i] = p
                cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], cand_ctx)})['count'])
                if cand_tok <= base_tok:
                    return (1, 1, 1, 1)
            return (1, 1, 1, 0)

        with ThreadPoolExecutor(max_workers=10) as ex:
            ora_res = list(ex.map(eval_oracle_one, items))
        o50 = round(sum(x[0] for x in ora_res) / 10.0, 2)
        osw = round(sum(x[1] for x in ora_res) / 10.0, 2)
        opr = round(sum(x[2] for x in ora_res) / 10.0, 2)
        obu = round(sum(x[3] for x in ora_res) / 10.0, 2)
        print(f'\n=== {ds} | T_sel_mean={np.mean(sel_times)*1000:.2f}ms | Nested Para Oracle: {o50} >= {osw} >= {opr} >= {obu} ===', flush=True)

        summary[ds] = {
            't_selection_ms_mean': round(float(np.mean(sel_times) * 1000), 2),
            't_selection_ms_p95': round(float(np.percentile(sel_times, 95) * 1000), 2),
            'oracle_para': {'o50': o50, 'oswap': osw, 'oprot': opr, 'obud': obu},
            'arms': {},
        }

        # 3. Slot-aware A+Budgeted-MMR (lambda=0.5 & 0.7) + DenseRAG_Swap
        q_embs = np.asarray(rag.embedding_model.batch_encode([it['question'] for it in items], norm=True), dtype=np.float32)
        q_emb_map = {it['id']: q_embs[idx] for idx, it in enumerate(items)}
        all_keys = rag.chunk_embedding_store.get_all_ids()
        all_embs = np.asarray(rag.chunk_embedding_store.get_embeddings(all_keys), dtype=np.float32)
        all_embs = all_embs / np.maximum(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-12)
        emb_map = {k: all_embs[i] for i, k in enumerate(all_keys)}

        for arm in ('SlotMMR_05', 'SlotMMR_07', 'DenseRAG_Swap'):
            out_dir = OUT_ROOT / ds / arm / 'full/items'
            out_dir.mkdir(parents=True, exist_ok=True)
            lam = 0.5 if arm == 'SlotMMR_05' else 0.7

            def work_arm(it):
                qid = it['id']
                out_p = out_dir / f'{qid}.json'
                if out_p.exists():
                    return json.loads(out_p.read_text())
                if arm == 'DenseRAG_Swap':
                    dr = dense_recs[qid]
                    rnk = dr['retrieved_passage_keys']
                    base_ctx = rnk[:5]
                    q_norm = norm_t(it['question'])
                    ctx_title_set = {norm_t(title_of(c)) for c in base_ctx}
                    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in base_ctx[:2])
                    add = None
                    for p in rnk[5:25]:
                        t = norm_t(title_of(p))
                        if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
                            add = p; break
                    if add is None:
                        for p in rnk[5:25]:
                            t = norm_t(title_of(p))
                            if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                                add = p; break
                    victims = get_victims(base_ctx, it['question'], [], sources, use_unique=False)
                    new_ctx = list(base_ctx); swapped = False
                    if add is not None and victims:
                        base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], base_ctx)})['count'])
                        for v in victims:
                            cand_ctx = list(base_ctx); cand_ctx[v] = add
                            cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], cand_ctx)})['count'])
                            if cand_tok <= base_tok:
                                new_ctx = cand_ctx; swapped = True; break
                    if not swapped:
                        rec = dict(dr); rec['changed'] = False
                        atomic(out_p, rec); return rec
                    ans, u, dt = call_reader_exact(rpc, it['question'], new_ctx)
                    emb_c = dr['cost']['embedding']
                    rec = {
                        'id': qid, 'question': it['question'], 'answer': ans,
                        'qa_context_keys': new_ctx, 'changed': True, 'status': 'success',
                        'runtime_gold_access': 'none',
                        'cost': {'embedding': emb_c, 'llm': u, 'total_tokens': int(emb_c['input_tokens']) + int(u['total_tokens'])},
                    }
                    atomic(out_p, rec); return rec

                # Slot-aware A+Budgeted-MMR: S_MMR(p, i) excludes evicted slot p_i
                ar = a_recs[qid]; abr = ab_recs[qid]
                rnk = ar['retrieved_passage_keys']
                base_ctx = rnk[:5]
                victims = get_victims(base_ctx, it['question'], ar.get('retrieval', {}).get('paths', []), sources, True)
                new_ctx = list(base_ctx); swapped = False
                if victims:
                    qv = q_emb_map[qid]
                    win = [p for p in rnk[5:25] if p in emb_map]
                    # Score all (p, i) pairs where redundancy is computed against C_0 \ {p_i}
                    pairs = []
                    for i in victims:
                        kept_vecs = np.stack([emb_map[base_ctx[j]] for j in range(5) if j != i and base_ctx[j] in emb_map], axis=0)
                        for p in win:
                            pv = emb_map[p]
                            score = lam * float(pv @ qv) - (1.0 - lam) * float(np.max(kept_vecs @ pv))
                            pairs.append((score, p, i))
                    pairs.sort(key=lambda x: -x[0])
                    if pairs:
                        base_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], base_ctx)})['count'])
                        # Test top-scoring slot-aware candidate pair (or first feasible among top slot-aware pairs for best p)
                        best_p = pairs[0][1]
                        for _, p, i in pairs:
                            if p != best_p:
                                continue
                            cand_ctx = list(base_ctx); cand_ctx[i] = p
                            cand_tok = int(rpc(f'{TOKENIZER}/tokenize', {'prompt': build_prompt(it['question'], cand_ctx)})['count'])
                            if cand_tok <= base_tok:
                                new_ctx = cand_ctx; swapped = True; break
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
                recs = list(ex.map(work_arm, items))
            ems, acs, toks, sw = [], [], [], 0
            for rec in recs:
                g_ans, g_p = gold_map[rec['id']]
                ems.append(mrqa_scores(rec['answer'], g_ans)[0])
                acs.append(int(g_p <= {key_to_para_id(k) for k in rec['qa_context_keys']}))
                toks.append(rec['cost']['total_tokens'])
                sw += int(bool(rec.get('changed', False)))
            ares = {
                'em_pct': round(float(np.mean(ems)) * 100, 2),
                'ac_pct': round(float(np.mean(acs)) * 100, 2),
                'e2e_tokens_mean': round(float(np.mean(toks)), 2),
                'swaps': sw,
            }
            summary[ds]['arms'][arm] = ares
            print(f'  {arm:14s}: EM={ares["em_pct"]:5.2f} AC_para@5={ares["ac_pct"]:5.2f} E2E={ares["e2e_tokens_mean"]:7.2f} Sw={sw}', flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / 'seed43-final-audit-summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
