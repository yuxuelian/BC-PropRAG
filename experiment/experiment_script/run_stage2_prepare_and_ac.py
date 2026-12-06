#!/usr/bin/env python3
"""Stage 2 Step A: Exact offline candidate selection & AC@5/ER@5 for:
- P0-01: Budgeted-MMR (6..50, lam=0.5/0.7), Slot-MMR (6..50, lam=0.5/0.7), Title-Budgeted-MMR (6..50, lam=0.5/0.7)
- P1-01: A+Rank-Swap (6..50), A+Title-Diversity (6..50)
Uses local bge-m3 on GPU 1 for exact query embeddings and local Qwen3.5-9B tokenizer.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from path_context import provenance  # noqa: E402
from replay_c10 import norm_t, title_of  # noqa: E402
from run_seed43_all_review_fixes import build_prompt  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, load_seed43_rag, seed43_queries  # noqa: E402
from run_seed43_final_audit import get_victims, key_to_para_id, load_gold_para_and_ans, norm_para  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402

RES_ROOT = ROOT / 'experiment/experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2/3128f9d-20261204'
R2_FIXES = RES_ROOT / 'seed43-r2-fixes'
FINAL_AUDIT = RES_ROOT / 'seed43-final-audit'
OUT_DIR = RES_ROOT / 'seed43-20261206-audit/stage2'
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOK_PATH = '/home/kaibo/old-2t/model-service/models/Qwen3.5-9B-AWQ-4bit'
BGE_PATH = '/home/kaibo/old-2t/model-service/models/bge-m3'
tok = AutoTokenizer.from_pretrained(TOK_PATH, trust_remote_code=True)


def tok_count(prompt: str) -> int:
    return len(tok.encode(prompt, add_special_tokens=True))


@torch.inference_mode()
def encode_queries_bge(texts: list[str], batch_size: int = 64) -> np.ndarray:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    btok = AutoTokenizer.from_pretrained(BGE_PATH)
    bmodel = AutoModel.from_pretrained(BGE_PATH, torch_dtype=torch.float16).to(device).eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = btok(texts[i:i + batch_size], padding=True, truncation=True, max_length=2048, return_tensors='pt').to(device)
        out = bmodel(**enc).last_hidden_state[:, 0]
        out = torch.nn.functional.normalize(out.float(), p=2, dim=-1)
        outs.append(out.cpu().numpy())
    del bmodel
    torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def try_swap_with_budget(q: str, ctx0: list[str], cand: str, victims: list[int], t0: int) -> list[str]:
    for i in victims:
        new_ctx = list(ctx0)
        new_ctx[i] = cand
        if tok_count(build_prompt(q, new_ctx)) <= t0:
            return new_ctx
    return ctx0


def main() -> None:
    summary: dict = {}
    all_plans: dict = {}
    need_llm_total = 0

    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        rag = load_seed43_rag(ds)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        sources = provenance(docs)
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        q_embs = encode_queries_bge([it['question'] for it in items])
        q_emb_map = {it['id']: q_embs[idx] for idx, it in enumerate(items)}

        all_keys = rag.chunk_embedding_store.get_all_ids()
        all_embs = np.asarray(rag.chunk_embedding_store.get_embeddings(all_keys), dtype=np.float32)
        all_embs = all_embs / np.maximum(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-12)
        emb_map = {k: all_embs[i] for i, k in enumerate(all_keys)}

        # Build cache of existing (qid, tuple(ctx)) -> record
        cache: dict[tuple[str, tuple[str, ...]], dict] = {}
        for bdir, arm in [
            (BASE_2X2, 'A'),
            (BASE_2X2, 'AB'),
            (R2_FIXES, 'A_BudgetedMMR_05'),
            (R2_FIXES, 'A_BudgetedMMR_07'),
            (FINAL_AUDIT, 'SlotMMR_05'),
            (FINAL_AUDIT, 'SlotMMR_07'),
        ]:
            d = bdir / ds / arm / 'full/items'
            if not d.exists():
                continue
            for it in items:
                p = d / f"{it['id']}.json"
                if p.exists():
                    rec = json.loads(p.read_text())
                    key = (it['id'], tuple(rec['qa_context_keys']))
                    if key not in cache:
                        cache[key] = rec

        a_recs = {it['id']: json.loads((BASE_2X2 / ds / 'A/full/items' / f"{it['id']}.json").read_text()) for it in items}

        arm_names = [
            'BudgetedMMR50_05', 'BudgetedMMR50_07',
            'SlotMMR50_05', 'SlotMMR50_07',
            'TitleBudgetedMMR50_05', 'TitleBudgetedMMR50_07',
            'RankSwap50', 'TitleDiversity50',
        ]
        arm_ctx: dict[str, dict[str, list[str]]] = {a: {} for a in arm_names}
        unique_missing: set[tuple[str, tuple[str, ...]]] = set()

        for it in items:
            qid = it['id']
            q = it['question']
            ra = a_recs[qid]
            ranking = ra['retrieved_passage_keys'][:50]
            ctx0 = ranking[:5]
            pool = ranking[5:]  # full 6..50
            paths = ra.get('retrieval', {}).get('paths', [])
            victims = get_victims(ctx0, q, paths, sources, use_unique=True)

            if not victims or not pool:
                for a in arm_names:
                    arm_ctx[a][qid] = ctx0
                continue

            t0 = tok_count(build_prompt(q, ctx0))
            ctx_titles = {norm_t(title_of(c)) for c in ctx0}

            # 1. RankSwap50: highest-ranked candidate in pool (6..50)
            arm_ctx['RankSwap50'][qid] = try_swap_with_budget(q, ctx0, pool[0], victims, t0)

            # 2. TitleDiversity50: highest-ranked candidate in pool (6..50) with uncovered title
            td_cand = None
            for p in pool:
                if norm_t(title_of(p)) not in ctx_titles:
                    td_cand = p
                    break
            arm_ctx['TitleDiversity50'][qid] = try_swap_with_budget(q, ctx0, td_cand, victims, t0) if td_cand else ctx0

            qv = q_emb_map[qid]
            ctx_vecs = np.stack([emb_map[c] for c in ctx0], axis=0)  # (5, D)
            pool_vecs = np.stack([emb_map[p] for p in pool], axis=0)  # (M, D)
            rel_scores = pool_vecs @ qv  # (M,)
            sim_mat = pool_vecs @ ctx_vecs.T  # (M, 5)
            max_sim = sim_mat.max(axis=1)

            for lam, tag in ((0.5, '05'), (0.7, '07')):
                # Budgeted-MMR (6..50), tie-break by smaller pool index (higher original rank)
                scores = lam * rel_scores - (1.0 - lam) * max_sim
                best_idx = max(range(len(pool)), key=lambda idx: (float(scores[idx]), -idx))
                arm_ctx[f'BudgetedMMR50_{tag}'][qid] = try_swap_with_budget(q, ctx0, pool[best_idx], victims, t0)

                # Title-Budgeted-MMR (6..50)
                valid_idxs = [idx for idx, p in enumerate(pool) if norm_t(title_of(p)) not in ctx_titles]
                if valid_idxs:
                    best_ti = max(valid_idxs, key=lambda idx: (float(scores[idx]), -idx))
                    arm_ctx[f'TitleBudgetedMMR50_{tag}'][qid] = try_swap_with_budget(q, ctx0, pool[best_ti], victims, t0)
                else:
                    arm_ctx[f'TitleBudgetedMMR50_{tag}'][qid] = ctx0

                # Slot-MMR (6..50)
                best_key = (-1e18, 0, 0)
                best_p_idx = 0
                for idx in range(len(pool)):
                    for i in victims:
                        other_max = float(np.max(np.delete(sim_mat[idx], i)))
                        sc = lam * float(rel_scores[idx]) - (1.0 - lam) * other_max
                        k_tuple = (sc, -idx, i)  # tie-break: higher rank, then lower-ranked victim slot
                        if k_tuple > best_key:
                            best_key = k_tuple
                            best_p_idx = idx
                v_ordered = sorted(
                    victims,
                    key=lambda i: (lam * float(rel_scores[best_p_idx]) - (1.0 - lam) * float(np.max(np.delete(sim_mat[best_p_idx], i))), i),
                    reverse=True,
                )
                arm_ctx[f'SlotMMR50_{tag}'][qid] = try_swap_with_budget(q, ctx0, pool[best_p_idx], v_ordered, t0)

        ds_sum = {}
        for a in arm_names:
            ac_cnt = 0
            er_sum = 0.0
            hits = 0
            miss = 0
            for it in items:
                qid = it['id']
                _, g_pids = gold_map[qid]
                ctx = arm_ctx[a][qid]
                pids = {key_to_para_id(k) for k in ctx}
                ac_cnt += int(g_pids.issubset(pids))
                er_sum += len(g_pids & pids) / max(1, len(g_pids))
                if (qid, tuple(ctx)) in cache:
                    hits += 1
                else:
                    miss += 1
                    unique_missing.add((qid, tuple(ctx)))
            ds_sum[a] = {
                'AC@5': round(ac_cnt / len(items) * 100, 2),
                'ER@5': round(er_sum / len(items) * 100, 2),
                'cache_hits': hits,
                'cache_miss': miss,
            }
        ds_sum['unique_missing_llm_calls'] = len(unique_missing)
        need_llm_total += len(unique_missing)
        summary[ds] = ds_sum
        all_plans[ds] = arm_ctx

    summary['total_unique_missing_llm_calls'] = need_llm_total
    atomic(OUT_DIR / 'stage2_ac_preview.json', summary)
    atomic(OUT_DIR / 'stage2_plans.json', all_plans)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
