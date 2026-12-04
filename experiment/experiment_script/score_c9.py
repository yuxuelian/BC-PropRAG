"""Offline paired C7a/C9 reader ablation scorer; requires a closed run."""
import hashlib
from math import comb
from pathlib import Path
import random
import sys

from replay_c9 import RESULTS, SOURCE, read
from runner_support import ROOT, atomic, sha
from score_matched_offline import answer_scores, read_rows, chunk_id, score_evidence


def main(out):
    m = read(out / 'run-manifest.json')
    if (m['status'], m['dataset'], m['stage'], m['requested']) != ('complete', 'hotpotqa', 'smoke-100', 100):
        raise ValueError('need closed canonical HotpotQA smoke-100')
    if read(out / 'closed.json') != dict(completed=100, failed=0):
        raise ValueError('incomplete accounting')
    data = ROOT / 'experiment/shared/00_1000_query'
    rows = read_rows(data / 'hotpotqa.jsonl')[:100]
    gold = {x['id']: x for x in read_rows(data / 'hotpotqa.official_gold_evidence.jsonl')}
    h0 = RESULTS / 'aligned-main-v1/hotpotqa/full/items'
    ids = [q['id'] for q in rows]
    if (m['ordered_ids_sha256'] != hashlib.sha256('\n'.join(ids).encode()).hexdigest()
            or set(p.stem for p in (out/'items').glob('*.json')) != set(ids)
            or sha(SOURCE/'run-manifest.json') != m['source_manifest_sha256']):
        raise ValueError('provenance mismatch')
    em = [0, 0, 0]
    f1 = [0., 0., 0.]
    support = [0, 0, 0]
    tokens = [0, 0, 0]
    diffs = []
    calls = proposals = completion_delta = prompt_delta = 0
    fields = {'id', 'source_sha256', 'context', 'answer', 'changed', 'proposed', 'prompt_tokens',
              'completion_tokens', 'embedding_tokens', 'runtime_gold_access', 'generation_calls'}
    for q in rows:
        qid = q['id']
        b = read(h0 / f'{qid}.json')
        path = SOURCE / 'items' / f'{qid}.json'
        c = read(path)
        x = read(out / 'items' / f'{qid}.json')
        in_context, old = x['context'], c['qa_context_keys']
        if (set(x) != fields or x['id'] != qid or x['runtime_gold_access'] != 'none'
                or sha(path) != x['source_sha256'] or b['question'] != q['question']
                or x['changed'] != (in_context != old) or int(x['changed']) != x['generation_calls']
                or len(in_context) != len(old) or in_context[0] != old[0]
                or len(set(in_context)) != len(old) or set(in_context) - set(c['retrieved_passage_keys'])
                or sum(a != b for a, b in zip(in_context, old)) > 1
                or x['embedding_tokens'] != c['cost']['embedding']['input_tokens']
                or x['prompt_tokens'] > c['cost']['llm']['input_tokens']
                or (not x['changed'] and (x['answer'] != c['answer']
                    or x['completion_tokens'] != c['cost']['llm']['output_tokens']))):
            raise ValueError(f'invalid paired artifact {qid}')
        evidence = {chunk_id(z['title'], z['text']) for z in gold[qid]['gold_evidence']['evidence']}
        answers = [b['answer'], c['answer'], x['answer']]
        scores = [answer_scores(a, q['answers']) for a in answers]
        diffs.append(int(scores[2][0] - scores[1][0]))
        for i, (e, f) in enumerate(scores):
            em[i] += e
            f1[i] += f
            ctx = [b['qa_context_keys'], old, in_context][i]
            support[i] += score_evidence(ctx, evidence, len(ctx))[1]
        baseline_cost = b['cost']
        h0_tokens = (baseline_cost['embedding']['input_tokens'] + baseline_cost['llm']['input_tokens']
                     + baseline_cost['llm']['output_tokens'])
        for i, t in enumerate([h0_tokens, c['cost']['total_tokens'],
                               x['embedding_tokens'] + x['prompt_tokens'] + x['completion_tokens']]):
            tokens[i] += t
        calls += x['generation_calls']
        proposals += x['proposed']
        prompt_delta += x['prompt_tokens'] - c['cost']['llm']['input_tokens']
        completion_delta += x['completion_tokens'] - c['cost']['llm']['output_tokens']
    if calls != m['max_generation_calls']:
        raise ValueError('call accounting mismatch')
    wins, losses = diffs.count(1), diffs.count(-1)
    discordant = wins + losses
    rng = random.Random(20261204)
    sims = sorted(sum(rng.choices(diffs, k=100)) for _ in range(20000))
    metrics = dict(arms=['H0', 'C7a', 'C9'], n=100, em_pct=em, f1_pct=f1, reader_full_support_pct=support,
                   total_pipeline_tokens=tokens, prompt_token_delta=prompt_delta, completion_token_delta=completion_delta,
                   wins=wins, losses=losses, ties=100-discordant, em_delta_ci95_pp=[sims[500], sims[19500]],
                   em_increase_exact_p=sum(comb(discordant, k) for k in range(wins, discordant+1))/(2**discordant),
                   proposals=proposals, accepted=calls, new_generation_calls=calls, reused_reader_outputs=100-calls)
    target = out / 'offline-metrics.json'
    if target.exists():
        raise FileExistsError(target)
    atomic(target, metrics)
    print(metrics)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
