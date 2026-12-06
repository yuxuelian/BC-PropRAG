#!/usr/bin/env python3
"""Stage 2 Step B: Evaluate the 2,148 unique missing (ds, qid, qa_context_keys) pairs
using the exact local vLLM Qwen3.5-9B-AWQ-4bit container on GPU 1 (port 12031),
then compute full EM/F1/ER@5/AC@5/Token metrics and paired McNemar + Holm statistics.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from replay_embedding_reuse_causal import LLM_MODEL, NoRedirect  # noqa: E402
from run_seed43_all_review_fixes import build_prompt  # noqa: E402
from run_seed43_experiment import SEED43_IDX_ROOT, seed43_queries  # noqa: E402
from run_seed43_final_audit import key_to_para_id, load_gold_para_and_ans, norm_para  # noqa: E402
from runner_support import DATASETS, atomic  # noqa: E402
from score_embedding_reuse_causal import holm_adjust, mrqa_scores  # noqa: E402

RES_ROOT = ROOT / 'experiment/experiment_results'
BASE_2X2 = RES_ROOT / 'seed43-2x2/3128f9d-20261204'
R2_FIXES = RES_ROOT / 'seed43-r2-fixes'
FINAL_AUDIT = RES_ROOT / 'seed43-final-audit'
OUT_DIR = RES_ROOT / 'seed43-20261206-audit/stage2'
LLM_BASES = ['http://127.0.0.1:12030/v1', 'http://127.0.0.1:12031/v1']
CACHE_JSONL = OUT_DIR / 'llm_eval_cache.jsonl'


def make_rpc():
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url: str, payload: dict | None = None) -> dict:
        req = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode('utf8'), {'Content-Type': 'application/json'}
        )
        for attempt in range(4):
            try:
                with opener.open(req, timeout=180) as r:
                    return json.loads(r.read().decode('utf8'))
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError('unreachable')

    return rpc


def ctx_hash(ds: str, qid: str, ctx: list[str]) -> str:
    h = hashlib.sha256(json.dumps([ds, qid, ctx], ensure_ascii=False).encode('utf8')).hexdigest()[:20]
    return h


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def main() -> None:
    rpc = make_rpc()
    print('Waiting for vLLM on ports 12030 (GPU0) and 12031 (GPU1)...', flush=True)
    for base_url in LLM_BASES:
        for _ in range(90):
            try:
                m = rpc(f'{base_url}/models')
                if any(x.get('id') == LLM_MODEL for x in m.get('data', [])):
                    print(f'vLLM ready on {base_url}!', flush=True)
                    break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f'vLLM did not become ready on {base_url}')

    plans = json.loads((OUT_DIR / 'stage2_plans.json').read_text())

    # Load existing disk cache from previous arms + our jsonl cache
    eval_cache: dict[str, dict] = {}
    if CACHE_JSONL.exists():
        for line in CACHE_JSONL.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                eval_cache[rec['key']] = rec

    # Seed eval_cache from existing arm outputs
    q_map: dict[tuple[str, str], str] = {}
    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        for it in items:
            q_map[(ds, it['id'])] = it['question']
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
                    k = ctx_hash(ds, it['id'], rec['qa_context_keys'])
                    if k not in eval_cache:
                        cost = rec.get('cost', {})
                        eval_cache[k] = {
                            'key': k,
                            'answer': rec['answer'],
                            'prompt_tokens': cost.get('qa_prompt_tokens', cost.get('prompt_tokens', 0)),
                            'completion_tokens': cost.get('qa_completion_tokens', cost.get('completion_tokens', 0)),
                        }

    # Collect missing tasks
    missing: dict[str, tuple[str, str, list[str]]] = {}
    for ds in DATASETS:
        for arm, qdict in plans[ds].items():
            for qid, ctx in qdict.items():
                k = ctx_hash(ds, qid, ctx)
                if k not in eval_cache and k not in missing:
                    missing[k] = (ds, qid, ctx)

    print(f'Total unique missing LLM calls to run: {len(missing)}', flush=True)
    lock = threading.Lock()
    done_cnt = 0
    t_start = time.perf_counter()

    def run_one(idx_item):
        idx, (k, (ds, qid, ctx)) = idx_item
        base_url = LLM_BASES[idx % len(LLM_BASES)]
        q = q_map[(ds, qid)]
        prompt = build_prompt(q, ctx)
        local_rpc = make_rpc()
        reply = local_rpc(
            f'{base_url}/chat/completions',
            {
                'model': LLM_MODEL,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0,
                'max_tokens': 4000,
                'enable_thinking': False,
                'chat_template_kwargs': {'enable_thinking': False},
            },
        )
        ans = reply['choices'][0]['message']['content'].strip()
        if ans.startswith('Answer:'):
            ans = ans[len('Answer:'):].strip()
        usage = reply.get('usage', {})
        return {
            'key': k,
            'answer': ans,
            'prompt_tokens': int(usage.get('prompt_tokens', 0)),
            'completion_tokens': int(usage.get('completion_tokens', 0)),
        }

    if missing:
        with CACHE_JSONL.open('a', encoding='utf8') as f_out:
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(run_one, (idx, it)) for idx, it in enumerate(missing.items())]
                for fut in as_completed(futs):
                    res = fut.result()
                    with lock:
                        eval_cache[res['key']] = res
                        f_out.write(json.dumps(res, ensure_ascii=False) + '\n')
                        f_out.flush()
                        done_cnt += 1
                        if done_cnt % 200 == 0 or done_cnt == len(missing):
                            el = time.perf_counter() - t_start
                            print(f'Progress: {done_cnt}/{len(missing)} ({el:.1f}s)', flush=True)

    # Compute full metrics & statistical tests vs AB
    arm_names = [
        'BudgetedMMR50_05', 'BudgetedMMR50_07',
        'SlotMMR50_05', 'SlotMMR50_07',
        'TitleBudgetedMMR50_05', 'TitleBudgetedMMR50_07',
        'RankSwap50', 'TitleDiversity50',
    ]
    metrics: dict = {a: {} for a in arm_names}
    ab_metrics: dict = {}
    paired_raw: dict[str, dict[str, dict]] = {a: {} for a in arm_names}

    for ds in DATASETS:
        items = seed43_queries(ds, 1000)
        docs = json.loads((SEED43_IDX_ROOT / ds / 'openie_results_prop_rag_shared.json').read_text())['docs']
        corpus_pids = {norm_para(*(d['passage'].split('\n', 1) if '\n' in d['passage'] else (d['passage'], ''))) for d in docs}
        gold_map = load_gold_para_and_ans(ds, corpus_pids)

        ab_recs = {it['id']: json.loads((BASE_2X2 / ds / 'AB/full/items' / f"{it['id']}.json").read_text()) for it in items}
        a_recs = {it['id']: json.loads((BASE_2X2 / ds / 'A/full/items' / f"{it['id']}.json").read_text()) for it in items}

        ab_em = []
        ab_ac = []
        for it in items:
            qid = it['id']
            ans, g_pids = gold_map[qid]
            rab = ab_recs[qid]
            ab_em.append(int(mrqa_scores(rab['answer'], ans)[0] > 0.5))
            ab_ac.append(int(g_pids.issubset({key_to_para_id(k) for k in rab['qa_context_keys']})))
        ab_metrics[ds] = {'EM': round(float(np.mean(ab_em)) * 100, 2), 'AC@5': round(float(np.mean(ab_ac)) * 100, 2)}

        for a in arm_names:
            ems, f1s, ers, acs, toks = [], [], [], [], []
            em_b = em_c = ac_b = ac_c = 0
            for idx, it in enumerate(items):
                qid = it['id']
                ans, g_pids = gold_map[qid]
                ctx = plans[ds][a][qid]
                k = ctx_hash(ds, qid, ctx)
                ev = eval_cache[k]
                em, f1 = mrqa_scores(ev['answer'], ans)
                em_i = int(em > 0.5)
                pids = {key_to_para_id(ck) for ck in ctx}
                ac_i = int(g_pids.issubset(pids))
                er_i = len(g_pids & pids) / max(1, len(g_pids))
                ems.append(em_i)
                f1s.append(f1)
                ers.append(er_i)
                acs.append(ac_i)
                # End-to-end tokens = A's embedding tokens + reader prompt + completion
                emb_tok = a_recs[qid].get('cost', {}).get('embedding_tokens', 0)
                toks.append(emb_tok + ev['prompt_tokens'] + ev['completion_tokens'])

                if ab_em[idx] == 1 and em_i == 0:
                    em_b += 1
                elif ab_em[idx] == 0 and em_i == 1:
                    em_c += 1
                if ab_ac[idx] == 1 and ac_i == 0:
                    ac_b += 1
                elif ab_ac[idx] == 0 and ac_i == 1:
                    ac_c += 1

            metrics[a][ds] = {
                'EM': round(float(np.mean(ems)) * 100, 2),
                'F1': round(float(np.mean(f1s)) * 100, 2),
                'ER@5': round(float(np.mean(ers)) * 100, 2),
                'AC@5': round(float(np.mean(acs)) * 100, 2),
                'Tokens': round(float(np.mean(toks)), 2),
            }
            paired_raw[a][ds] = {
                'dEM': round(ab_metrics[ds]['EM'] - metrics[a][ds]['EM'], 2),
                'em_b': em_b, 'em_c': em_c, 'em_p': mcnemar_exact(em_b, em_c),
                'dAC': round(ab_metrics[ds]['AC@5'] - metrics[a][ds]['AC@5'], 2),
                'ac_b': ac_b, 'ac_c': ac_c, 'ac_p': mcnemar_exact(ac_b, ac_c),
            }

    for a in arm_names:
        metrics[a]['macro'] = {
            k: round(float(np.mean([metrics[a][ds][k] for ds in DATASETS])), 2)
            for k in ('EM', 'F1', 'ER@5', 'AC@5', 'Tokens')
        }

    # Holm corrections:
    # Family A: 4 MMR (6..50) x 3 datasets = 12 tests
    fam_mmr4 = ['BudgetedMMR50_05', 'BudgetedMMR50_07', 'SlotMMR50_05', 'SlotMMR50_07']
    # Family B: 6 MMR (6..50, incl TitleBudgetedMMR) x 3 datasets = 18 tests
    fam_mmr6 = fam_mmr4 + ['TitleBudgetedMMR50_05', 'TitleBudgetedMMR50_07']
    # Family C: 2 simple baselines x 3 datasets = 6 tests
    fam_simple = ['RankSwap50', 'TitleDiversity50']

    def apply_holm(fam: list[str], metric_key: str) -> dict:
        pvals = {f'{a}:{ds}': paired_raw[a][ds][metric_key] for a in fam for ds in DATASETS}
        adj = holm_adjust(pvals)
        return {k: round(v, 6) for k, v in adj.items()}

    out = {
        'ab_metrics': ab_metrics,
        'arm_metrics': metrics,
        'paired_raw': paired_raw,
        'holm_mmr4_12way_em': apply_holm(fam_mmr4, 'em_p'),
        'holm_mmr4_12way_ac': apply_holm(fam_mmr4, 'ac_p'),
        'holm_mmr6_18way_em': apply_holm(fam_mmr6, 'em_p'),
        'holm_mmr6_18way_ac': apply_holm(fam_mmr6, 'ac_p'),
        'holm_simple_6way_em': apply_holm(fam_simple, 'em_p'),
        'holm_simple_6way_ac': apply_holm(fam_simple, 'ac_p'),
    }
    atomic(OUT_DIR / 'stage2_full_results.json', out)
    print(json.dumps(out['arm_metrics'], ensure_ascii=False, indent=2))
    print('=== Holm 18-way AC@5 ===')
    print(json.dumps(out['holm_mmr6_18way_ac'], ensure_ascii=False, indent=2))
    print('=== Holm 6-way Simple AC@5 ===')
    print(json.dumps(out['holm_simple_6way_ac'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
