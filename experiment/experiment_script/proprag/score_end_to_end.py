#!/usr/bin/env python3
"""Offline-only Gold scorer for completed PropRAG item artifacts."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from runner_support import ROOT,DATASETS,atomic,rows
def norm(x):
 import re,string
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',re.sub(f'[{re.escape(string.punctuation)}]',' ',x.lower())).split())
def f1(a,b):
 aa,bb=norm(a).split(),norm(b).split(); common=sum((Counter(aa)&Counter(bb)).values());return 0 if not common else 2*common/(len(aa)+len(bb))
def pkey(title,text):return 'chunk-'+hashlib.md5(f'{title}\n{text}'.encode()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=DATASETS,required=True);ap.add_argument('--run-dir',type=Path,required=True);a=ap.parse_args();run=a.run_dir.resolve()
 if not (run/'closed.json').is_file():raise SystemExit('runtime not closed')
 gold_answers={x['id']:x.get('answers',[]) for x in rows(ROOT/'experiment/shared/00_1000_query'/f'{a.dataset}.jsonl')};gold_ev={x['id']:{pkey(y['title'],y['text']) for y in (x.get('official_evidence') or {}).get('evidence',[])} for x in rows(ROOT/'experiment/shared/00_1000_query'/f'{a.dataset}.official_gold_evidence.jsonl')}
 out=[]
 for p in sorted((run/'items').glob('*.json')):
  x=json.loads(p.read_text());qid=x['query_id']; pred=x['answer'];answers=gold_answers[qid]; ev=gold_ev.get(qid,set());got=set(x['retrieved_passage_keys']);out.append({'query_id':qid,'em':max([norm(pred)==norm(z) for z in answers],default=False),'token_f1':max([f1(pred,z) for z in answers],default=0),'recall_at_10':len(got&ev)/len(ev) if ev else None,'full_evidence_at_10':bool(ev and ev<=got),'gold_evidence_count':len(ev),'resource':x['resource']})
 n=len(out); mean=lambda k:sum(float(x[k]) for x in out if x[k] is not None)/sum(x[k] is not None for x in out) if any(x[k] is not None for x in out) else None
 summary={'schema_version':1,'dataset':a.dataset,'run_dir':str(run),'gold_access':'offline_only_after_runtime','runtime_gold_access':'none','completed_items':n,'answer_metrics':{'em':mean('em'),'token_f1':mean('token_f1'),'denominator':n},'retrieval_metrics':{'recall_at_10':mean('recall_at_10'),'full_evidence_at_10':mean('full_evidence_at_10')},'resource_metrics':{'llm_calls':sum(x['resource']['llm_calls'] for x in out),'total_tokens':sum(x['resource']['total_tokens'] or 0 for x in out),'wall_seconds':sum(x['resource']['wall_seconds'] for x in out)}}
 (run/'per-query-offline-metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out));atomic(run/'offline-metrics.json',summary);print(run/'offline-metrics.json')
if __name__=='__main__':main()
