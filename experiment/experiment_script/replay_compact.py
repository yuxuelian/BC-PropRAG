"""Paired reader replay on frozen PropRAG evidence (no retrieval or Gold input)."""
import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from string import Template
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler, Request

from path_compact import compact_context
from path_context import provenance
from runner_support import ROOT, DATASETS, atomic, runtime_items, sha

BASE = 'http://127.0.0.1:9999/v1'
MODEL = 'Qwen3.5-9B-AWQ-4bit'
PROMPT = Template('Use the following retrieved Wikipedia passages to answer the question. Return only `Answer: <concise answer>`.\n\n${passages}Question: $question\nAnswer:')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=DATASETS)
    p.add_argument('output', type=Path)
    p.add_argument('--stage', choices=['smoke-1', 'smoke-100'], required=True)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--format-only', action='store_true', help='Remove repeated passage labels without changing evidence')
    p.add_argument('--selector', choices=('v1', 'conservative', 'entity_safe'), default='v1')
    p.add_argument('--protect-top', type=int, default=0)
    args = p.parse_args()
    n = 1 if args.stage == 'smoke-1' else 100
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'experiment/experiment_results/path-compact') or args.workers != 10:
        p.error('invalid output owner or workers')
    src = ROOT / 'experiment/experiment_results/aligned-main-v1' / args.dataset / 'full'
    sm = json.loads((src / 'run-manifest.json').read_text())
    all_items = runtime_items(args.dataset, 1000)
    digest = hashlib.sha256('\n'.join(r['id'] for r in all_items).encode()).hexdigest()
    if sm['status'] != 'complete' or sm['ordered_ids_sha256'] != digest:
        raise ValueError('frozen baseline ordering mismatch')
    index = ROOT / 'experiment/shared/02_indexs' / args.dataset
    if sha(index / 'SEALED.json') != sm['index_fingerprint']['sealed_sha256']:
        raise ValueError('source index seal mismatch')
    oi = index / 'openie_results_prop_rag_shared.json'
    if sha(oi) != sm['index_fingerprint']['files'][oi.name]:
        raise ValueError('source proposition hash mismatch')
    provenance_map = provenance(json.loads(oi.read_text())['docs'])
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(BASE + '/models', timeout=5) as response:
        if MODEL not in {d['id'] for d in json.load(response)['data']}:
            raise ValueError('model identity mismatch')
    out.mkdir(parents=True)
    manifest = dict(dataset=args.dataset, stage=args.stage, n=n, workers=10,
                    source=str(src), source_sha256=sha(src / 'run-manifest.json'),
                    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    gold_used=False, scope='reader-only replay', model=MODEL, endpoint=BASE,
                    format_only=args.format_only, selector=args.selector, protect_top=args.protect_top, planned_max_llm_calls=2*n, retries=0, status='running')
    atomic(out / 'manifest.json', manifest)

    def one(entry):
        i, q = entry
        record = json.loads((src / 'items' / (q['id'] + '.json')).read_text())
        if record['question'] != q['question'] or record['status'] != 'success' or record['id'] != q['id']:
            raise ValueError('frozen item mismatch')
        keys = record['qa_context_keys']
        if not all(k.startswith('chunk-') for k in keys):
            raise ValueError('invalid passage key')
        contexts = {'control': keys, 'compact': keys if args.format_only else compact_context(keys, q['question'], record['retrieval']['paths'], provenance_map, args.selector, args.protect_top)}
        result = {'id': q['id'], 'changed': contexts['control'] != contexts['compact'] or bool(keys and args.format_only)}
        for arm in (('control','compact') if i%2==0 else ('compact','control')):
            if not result['changed'] and 'control' in result:
                result['compact'] = dict(result['control'], reused=True)
                continue
            if not result['changed'] and 'compact' in result:
                result['control'] = dict(result['compact'], reused=True)
                continue
            label = '' if args.format_only and arm == 'compact' else 'Wikipedia Title: '
            prompt = PROMPT.substitute(question=q['question'], passages=''.join(label+k.removeprefix('chunk-')+'\n\n' for k in contexts[arm]))
            payload = dict(model=MODEL, messages=[dict(role='user',content=prompt)], temperature=0,
                           max_tokens=4000, enable_thinking=False, chat_template_kwargs=dict(enable_thinking=False))
            request = Request(BASE+'/chat/completions', json.dumps(payload).encode(), {'Content-Type':'application/json'})
            start = time.monotonic()
            with opener.open(request, timeout=90) as response:
                reply = json.load(response)
            choice, = reply['choices']
            if reply['model'] != MODEL or choice['finish_reason'] != 'stop':
                raise ValueError('unexpected response')
            result[arm] = dict(answer=choice['message']['content'].split('Answer:',1)[-1].strip(),
                               tokens=reply['usage']['total_tokens'], latency=time.monotonic()-start, reused=False)
        atomic(out/'items'/(hashlib.sha256(q['id'].encode()).hexdigest()+'.json'), result)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, enumerate(all_items[:n])))
        manifest['status'] = 'success'
    except Exception:
        manifest['status'] = 'failed'
        raise
    finally:
        atomic(out/'manifest.json', manifest)


if __name__ == '__main__':
    main()
