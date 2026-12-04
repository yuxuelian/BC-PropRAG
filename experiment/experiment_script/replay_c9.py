"""HotpotQA C7a reader replay: ablate one token-capped linked-hop swap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import Request, ProxyHandler, build_opener

from path_context import provenance, select_context
from replay_compact import BASE, MODEL, PROMPT, NoRedirect
from runner_support import ROOT, atomic, runtime_items, sha

RESULTS = ROOT / 'experiment/experiment_results'
SOURCE = RESULTS / 'inmem-path-c7/9ad1785-full-20261204/hotpotqa/full'
TOKENIZER = 'http://127.0.0.1:12030'


def read(path):
    return json.loads(path.read_text())


def prompt(keys, question):
    return PROMPT.substitute(question=question, passages=''.join(
        f'Wikipedia Title: {key.removeprefix("chunk-")}\n\n' for key in keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke-1', 'smoke-100'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(RESULTS / 'c9'):
        parser.error('invalid output root')
    n = 1 if args.stage == 'smoke-1' else 100
    queries = runtime_items('hotpotqa', 1000)
    manifest = read(SOURCE / 'run-manifest.json')
    ids_hash = lambda rows: hashlib.sha256('\n'.join(q['id'] for q in rows).encode()).hexdigest()
    index = ROOT / 'experiment/shared/02_indexs/hotpotqa'
    oi = index / 'openie_results_prop_rag_shared.json'
    fingerprint = manifest['index_fingerprint']
    if (manifest['status'] != 'complete' or manifest['ordered_ids_sha256'] != ids_hash(queries)
            or sha(Path(manifest['runtime_query_file'])) != manifest['runtime_query_sha256']
            or sha(index / 'SEALED.json') != fingerprint['sealed_sha256']
            or sha(oi) != fingerprint['files'][oi.name]):
        raise ValueError('frozen control mismatch')
    sources = provenance(read(oi)['docs'])
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def rpc(url, payload=None):
        request = Request(url) if payload is None else Request(
            url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        with opener.open(request, timeout=90) as result:
            return json.load(result)

    for endpoint in (BASE, TOKENIZER + '/v1'):
        if MODEL not in {x['id'] for x in rpc(endpoint + '/models')['data']}:
            raise ValueError('model mismatch')

    def decide(q):
        path = SOURCE / 'items' / f'{q["id"]}.json'
        x = read(path)
        k = x['budget_k']
        ranking, original = x['retrieved_passage_keys'], x['qa_context_keys']
        if (x['id'] != q['id'] or x['question'] != q['question'] or x['status'] != 'success'
                or original != ranking[:k] or len(ranking) != len(set(ranking))
                or x['runtime_gold_access'] != 'none' or x['retrieval']['fallback'] is not None
                or x['cost']['embedding']['calls'] != 1):
            raise ValueError('invalid control item')
        candidate = select_context(ranking, x['retrieval']['paths'], sources, k)
        old_count = x['cost']['llm']['input_tokens']
        payload = dict(model=MODEL, messages=[dict(role='user', content=prompt(candidate, q['question']))],
                       chat_template_kwargs=dict(enable_thinking=False))
        proposed = candidate != original
        def tokenize(body):
            return rpc(TOKENIZER + '/tokenize', body)['count']
        if proposed:
            original_body = dict(payload, messages=[dict(role='user', content=prompt(original, q['question']))])
            if tokenize(original_body) != old_count:
                raise ValueError('tokenizer drift vs actual control usage')
            count = tokenize(payload)
        else:
            count = old_count
        changed = proposed and count <= old_count
        record = dict(id=q['id'], source_sha256=sha(path), context=candidate if changed else original,
                      answer=x['answer'], changed=changed, proposed=proposed, prompt_tokens=old_count,
                      completion_tokens=x['cost']['llm']['output_tokens'], embedding_tokens=x['cost']['embedding']['input_tokens'],
                      runtime_gold_access='none', generation_calls=int(changed))
        return record, payload, count

    out.mkdir(parents=True, exist_ok=False)
    (out / 'items').mkdir()
    run = dict(candidate='C9', dataset='hotpotqa', stage=args.stage, requested=n, status='preparing',
               commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
               source=str(SOURCE), source_manifest_sha256=sha(SOURCE/'run-manifest.json'),
               ordered_ids_sha256=ids_hash(queries[:n]), sealed_sha256=fingerprint['sealed_sha256'],
               reader=BASE, tokenizer=TOKENIZER, model=MODEL, workers=10, retries=0,
               max_tokenizer_requests=2*n, selected_max_new_tokens=4000, gold_used=False)
    atomic(out / 'run-manifest.json', run)

    def infer(entry):
        rec, payload, count = entry
        if rec['changed']:
            reply = rpc(BASE + '/chat/completions', dict(payload, temperature=0, max_tokens=4000, enable_thinking=False))
            choice, = reply['choices']
            usage = reply['usage']
            content = choice['message']['content']
            if (reply['model'] != MODEL or choice['finish_reason'] != 'stop' or not content
                    or usage['prompt_tokens'] != count
                    or usage['total_tokens'] != count + usage['completion_tokens']):
                raise ValueError('reader output or measured token mismatch')
            rec.update(answer=content.split('Answer:', 1)[-1].strip(), prompt_tokens=count,
                       completion_tokens=usage['completion_tokens'])
        atomic(out / 'items' / f'{rec["id"]}.json', rec)

    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            entries = list(pool.map(decide, queries[:n]))
            run.update(status='running', max_generation_calls=sum(x[0]['generation_calls'] for x in entries))
            atomic(out / 'run-manifest.json', run)
            list(pool.map(infer, entries))
        run.update(status='complete', completed=n)
        atomic(out / 'closed.json', dict(completed=n, failed=0))
    except Exception:
        run.update(status='failed')
        raise
    finally:
        atomic(out / 'run-manifest.json', run)


if __name__ == '__main__':
    main()
