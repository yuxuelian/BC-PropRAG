#!/usr/bin/env python3
"""HotpotQA C7a reader replay: ablate marginal-gain, uniqueness-guarded single-slot swap (C10)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import ProxyHandler, Request, build_opener

from path_context import provenance
from replay_compact import BASE, MODEL, PROMPT, NoRedirect
from runner_support import ROOT, atomic, runtime_items, sha

RESULTS = ROOT / 'experiment/experiment_results'
C7A_ROOT = RESULTS / 'inmem-path-c7/9ad1785-full-20261204'
TOKENIZER = 'http://127.0.0.1:12030'


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf8'))


def title_of(ck: str) -> str:
    return ck.removeprefix('chunk-').split('\n', 1)[0].strip()


def norm_t(text: str) -> str:
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', text.casefold()).split())


def has_phrase(haystack: str, needle: str) -> bool:
    return bool(re.search(r'(?:^|\s)' + re.escape(needle) + r'(?:$|\s)', haystack))


def render_prompt(keys: list[str], question: str) -> str:
    return PROMPT.substitute(
        question=question,
        passages=''.join(f'Wikipedia Title: {k.removeprefix("chunk-")}\n\n' for k in keys),
    )


def propose_c10_swaps(
    ranking: list[str],
    question: str,
    paths: list[dict],
    sources: dict[str, set[str]],
    budget: int,
) -> tuple[str | None, list[int], str]:
    """Return (addition_key, ordered_replaceable_victim_indices, reason)."""
    ctx = ranking[:budget]
    pool = ranking[budget:]
    if budget < 2 or not pool:
        return None, [], 'no_pool'

    q_norm = norm_t(question)
    ctx_titles = [norm_t(title_of(c)) for c in ctx]
    ctx_title_set = set(ctx_titles)
    top1_body = norm_t(ctx[0].removeprefix('chunk-'))
    top2_body = ' '.join(norm_t(c.removeprefix('chunk-')) for c in ctx[:2])

    # 1. Identify highest-priority uncovered addition in C7a's Top-50 pool
    addition = None
    reason = 'none'
    for p in pool:
        t = norm_t(title_of(p))
        if len(t) >= 4 and t not in ctx_title_set and has_phrase(q_norm, t):
            addition = p
            reason = 'uncovered_question_title'
            break
    if addition is None:
        for p in pool[:20]:
            t = norm_t(title_of(p))
            if len(t) >= 5 and t not in ctx_title_set and has_phrase(top2_body, t):
                addition = p
                reason = 'uncovered_top2_bridge_title'
                break
    if addition is None:
        return None, [], 'no_uncovered_addition'

    # 2. Identify passages in ctx[1:budget] that uniquely carry a selected path proposition
    ctx_set = set(ctx)
    sole_path_carriers: set[str] = set()
    for path in paths[:5]:
        for pk in path.get('proposition_keys', []):
            carriers = ctx_set & sources.get(pk, set())
            if len(carriers) == 1:
                sole_path_carriers.update(carriers)

    title_counts: dict[str, int] = {}
    for t in ctx_titles:
        title_counts[t] = title_counts.get(t, 0) + 1

    # 3. Order replaceable victims: duplicate titles first (lowest rank first), then non-unique/non-anchored slots
    dup_victims = []
    other_victims = []
    for i in range(budget - 1, 0, -1):
        ck = ctx[i]
        t = ctx_titles[i]
        if title_counts[t] > 1:
            dup_victims.append(i)
            continue
        if ck in sole_path_carriers:
            continue
        if len(t) >= 4 and (has_phrase(q_norm, t) or has_phrase(top1_body, t)):
            continue
        other_victims.append(i)

    victims = dup_victims + other_victims
    if not victims:
        return addition, [], f'{reason}_no_replaceable_victim'
    return addition, victims, reason


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke-1', 'smoke-100', 'full'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', choices=('hotpotqa', 'two_wiki', 'musique'), default='hotpotqa')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()

    out = args.output.resolve()
    if not out.is_relative_to(RESULTS / 'c10'):
        parser.error('invalid output root')

    source = C7A_ROOT / args.dataset / 'full'
    n = {'smoke-1': 1, 'smoke-100': 100, 'full': 1000}[args.stage]
    queries = runtime_items(args.dataset, 1000)
    manifest = read(source / 'run-manifest.json')
    ids_hash = lambda rows_list: hashlib.sha256('\n'.join(q['id'] for q in rows_list).encode()).hexdigest()

    index = ROOT / 'experiment/shared/02_indexs' / args.dataset
    oi = index / 'openie_results_prop_rag_shared.json'
    fingerprint = manifest['index_fingerprint']
    if (
        manifest['status'] != 'complete'
        or manifest['ordered_ids_sha256'] != ids_hash(queries)
        or sha(Path(manifest['runtime_query_file'])) != manifest['runtime_query_sha256']
        or sha(index / 'SEALED.json') != fingerprint['sealed_sha256']
        or sha(oi) != fingerprint['files'][oi.name]
    ):
        raise ValueError('frozen control mismatch')

    sources = provenance(read(oi)['docs'])
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url: str, payload: dict | None = None) -> dict:
        req = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode('utf8'), {'Content-Type': 'application/json'}
        )
        with opener.open(req, timeout=90) as resp:
            return json.load(resp)

    for endpoint in (BASE, TOKENIZER + '/v1'):
        if MODEL not in {x['id'] for x in rpc(endpoint + '/models')['data']}:
            raise ValueError('model mismatch')

    def decide(q: dict):
        existing_path = out / 'items' / f'{q["id"]}.json'
        if existing_path.exists():
            try:
                ex = read(existing_path)
                if ex.get('status') == 'success' and ex.get('id') == q['id']:
                    return ex, None, ex['prompt_tokens'], True
            except Exception:  # noqa: BLE001
                pass
        path = source / 'items' / f'{q["id"]}.json'
        x = read(path)
        k = int(x['budget_k'])
        ranking, original = x['retrieved_passage_keys'], x['qa_context_keys']
        if (
            x['id'] != q['id']
            or x['question'] != q['question']
            or x['status'] != 'success'
            or original != ranking[:k]
            or len(ranking) != len(set(ranking))
            or x['runtime_gold_access'] != 'none'
            or x['retrieval']['fallback'] is not None
            or x['cost']['embedding']['calls'] != 1
        ):
            raise ValueError('invalid control item')

        old_count = int(x['cost']['llm']['input_tokens'])
        addition, victims, reason = propose_c10_swaps(ranking, q['question'], x['retrieval']['paths'], sources, k)
        proposed = addition is not None and len(victims) > 0
        chosen_ctx = original
        chosen_payload = None
        chosen_count = old_count
        chosen_victim = None
        tok_calls = 0

        if proposed:
            orig_body = dict(
                model=MODEL,
                messages=[dict(role='user', content=render_prompt(original, q['question']))],
                chat_template_kwargs=dict(enable_thinking=False),
            )
            tok_calls += 1
            if rpc(TOKENIZER + '/tokenize', orig_body)['count'] != old_count:
                raise ValueError('tokenizer drift vs actual control usage')

            for v_idx in victims:
                cand = list(original)
                cand[v_idx] = addition
                body = dict(
                    model=MODEL,
                    messages=[dict(role='user', content=render_prompt(cand, q['question']))],
                    chat_template_kwargs=dict(enable_thinking=False),
                )
                tok_calls += 1
                cnt = int(rpc(TOKENIZER + '/tokenize', body)['count'])
                if cnt <= old_count:
                    chosen_ctx = cand
                    chosen_payload = body
                    chosen_count = cnt
                    chosen_victim = v_idx
                    break

        changed = chosen_victim is not None
        rec = dict(
            id=q['id'],
            status='success',
            source_sha256=sha(path),
            context=chosen_ctx,
            answer=x['answer'],
            changed=changed,
            proposed=proposed,
            swap_reason=reason,
            victim_rank=chosen_victim,
            addition_rank=ranking.index(addition) if addition is not None else None,
            prompt_tokens=old_count,
            completion_tokens=int(x['cost']['llm']['output_tokens']),
            embedding_tokens=int(x['cost']['embedding']['input_tokens']),
            tokenizer_calls=tok_calls,
            runtime_gold_access='none',
            generation_calls=int(changed),
        )
        return rec, chosen_payload, chosen_count, False

    (out / 'items').mkdir(parents=True, exist_ok=True)
    run = dict(
        candidate='C10',
        dataset=args.dataset,
        stage=args.stage,
        requested=n,
        status='preparing',
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source=str(source),
        source_manifest_sha256=sha(source / 'run-manifest.json'),
        ordered_ids_sha256=ids_hash(queries[:n]),
        sealed_sha256=fingerprint['sealed_sha256'],
        reader=BASE,
        tokenizer=TOKENIZER,
        model=MODEL,
        workers=args.workers,
        retries=0,
        gold_used=False,
    )
    atomic(out / 'run-manifest.json', run)

    def infer(entry):
        rec, payload, count, reused = entry
        if reused:
            return
        if rec['changed']:
            reply = rpc(BASE + '/chat/completions', dict(payload, temperature=0, max_tokens=4000, enable_thinking=False))
            choice, = reply['choices']
            usage = reply['usage']
            content = choice['message']['content']
            if (
                reply['model'] != MODEL
                or choice['finish_reason'] != 'stop'
                or not content
                or usage['prompt_tokens'] != count
                or usage['total_tokens'] != count + usage['completion_tokens']
            ):
                raise ValueError('reader output or measured token mismatch')
            rec.update(
                answer=content.split('Answer:', 1)[-1].strip(),
                prompt_tokens=count,
                completion_tokens=int(usage['completion_tokens']),
            )
        atomic(out / 'items' / f'{rec["id"]}.json', rec)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            entries = list(pool.map(decide, queries[:n]))
            run.update(
                status='running',
                proposed_swaps=sum(int(e[0]['proposed']) for e in entries),
                accepted_swaps=sum(int(e[0]['changed']) for e in entries),
                max_generation_calls=sum(int(e[0]['generation_calls']) for e in entries),
                total_tokenizer_calls=sum(int(e[0]['tokenizer_calls']) for e in entries),
            )
            atomic(out / 'run-manifest.json', run)
            list(pool.map(infer, entries))
        run.update(status='complete', completed=n)
        atomic(out / 'closed.json', dict(status='closed', completed=n, failed=0, runtime_gold_access='none'))
    except Exception:
        run.update(status='failed')
        raise
    finally:
        atomic(out / 'run-manifest.json', run)


if __name__ == '__main__':
    main()
