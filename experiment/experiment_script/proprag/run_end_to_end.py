#!/usr/bin/env python3
"""Dataset-local, resumable, Gold-blind PropRAG retrieval and QA runner."""
from __future__ import annotations
import argparse,hashlib,json,shutil,time
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from pathlib import Path
from openai import OpenAI
from runner_support import ROOT,DATASETS,atomic,index_fingerprint,load_rag,runtime_items

def done(p):
 try:return json.loads(p.read_text()).get('status')=='success'
 except:return False

def contract(dataset,items,workers):
 return {'schema_version':3,'dataset':dataset,'limit':len(items),'workers':workers,'topology':'one_dataset_local_shared_read_only_rag_index; worker_local_beam_search_and_openai_client','runtime_gold_access':'none','index_fingerprint':index_fingerprint(dataset),'generation':{'endpoint':'http://127.0.0.1:9999/v1','model':'Qwen3.5-9B-AWQ-4bit','temperature':0,'max_tokens':4000,'enable_thinking':False},'ordered_ids_sha256':hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()}

def compatible(previous,current):
 keys=('dataset','topology','runtime_gold_access','index_fingerprint','generation')
 return all(previous.get(key)==current.get(key) for key in keys)

def same_output_contract(previous,current):
 keys=('schema_version','dataset','limit','workers','topology','runtime_gold_access','index_fingerprint','generation','ordered_ids_sha256')
 return all(previous.get(key)==current.get(key) for key in keys)

def reuse_prefix(source,out,items,current):
 source=source.resolve(); manifest=source/'run-manifest.json'; closed=source/'closed.json'; source_items=source/'items'
 if not manifest.is_file() or not closed.is_file() or not source_items.is_dir():raise SystemExit(f'invalid resume source: {source}')
 previous=json.loads(manifest.read_text()); state=json.loads(closed.read_text())
 if state.get('status')!='closed' or not compatible(previous,current):raise SystemExit('resume source contract is incompatible or not closed')
 source_limit=int(previous.get('limit',0))
 if source_limit<1 or source_limit>len(items):raise SystemExit('resume source is not a valid canonical prefix')
 source_ids=[x['id'] for x in runtime_items(current['dataset'],source_limit)]
 if previous.get('ordered_ids_sha256')!=hashlib.sha256('\n'.join(source_ids).encode()).hexdigest():raise SystemExit('resume source ordered-ID hash mismatch')
 if state.get('completed')!=source_limit:raise SystemExit('resume source is incomplete')
 destination=out/'items'; reused=[]
 for item in items[:source_limit]:
  src=source_items/f"{item['id']}.json"
  if not done(src):raise SystemExit(f'missing valid source item: {src}')
  row=json.loads(src.read_text())
  if row.get('query_id')!=item['id'] or row.get('question')!=item['question']:raise SystemExit(f'source item contract mismatch: {src}')
  dst=destination/src.name
  if dst.exists() and not done(dst):raise SystemExit(f'destination has malformed item: {dst}')
  if not dst.exists():shutil.copy2(src,dst)
  reused.append(item['id'])
 return {'source_run_dir':str(source),'reused_count':len(reused),'reused_ordered_ids_sha256':hashlib.sha256('\n'.join(reused).encode()).hexdigest()}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=DATASETS,required=True);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--limit',type=int,required=True,choices=(1,10,100,1000));ap.add_argument('--workers',type=int,default=5);ap.add_argument('--max-query-retries',type=int,default=3);ap.add_argument('--resume-from',type=Path,default=None,help='closed compatible canonical-prefix run to reuse into a new full output root');a=ap.parse_args()
 if a.workers<1 or a.max_query_retries<0:raise SystemExit('workers/retries must be non-negative')
 out=a.output_dir.resolve();owner=(ROOT/'experiment/experiment_results/proprag-main-2026-10-10').resolve()
 if owner not in out.parents:raise SystemExit(f'output must be under {owner}')
 items=runtime_items(a.dataset,a.limit);result=out/'items';result.mkdir(parents=True,exist_ok=True);current=contract(a.dataset,items,a.workers)
 existing=out/'run-manifest.json'
 prior_resume=None
 if existing.is_file():
  old=json.loads(existing.read_text())
  if not same_output_contract(old,current):raise SystemExit('existing output contract differs; use a new output directory')
  prior_resume=old.get('resume')
 resume=prior_resume
 if a.resume_from is not None:
  if existing.is_file() and any(result.iterdir()):raise SystemExit('resume-from requires an empty new output directory')
  resume=reuse_prefix(a.resume_from,out,items,current);current['resume']=resume
 atomic(out/'run-manifest.json',current)
 pending=[x for x in items if not done(result/f"{x['id']}.json")];print(f'pending={len(pending)}/{len(items)} reused={0 if resume is None else resume["reused_count"]} workers={a.workers}',flush=True)
 # Exactly one dataset-local RAG/index. Query-local beam finder state is created
 # inside PropRAG.graph_search_with_proposition_entities for each worker task.
 rag=load_rag(a.dataset)
 def one(item):
  started=time.perf_counter();ids,scores,paths,entities,_=rag.graph_search_with_proposition_entities(item['question'],link_top_k=rag.global_config.linking_top_k,passage_node_weight=rag.global_config.passage_node_weight,two_stage_processing=True,focus_top_k=50)
  keys=[rag.passage_node_keys[int(i)] for i in ids[:10]];passages=[rag.chunk_embedding_store.get_row(k)['content'] for k in keys]
  prompt='Use the following retrieved Wikipedia passages to answer the question. Return only `Answer: <concise answer>`.\n\n'+''.join(f'Wikipedia Title: {p}\n\n' for p in passages)+f'Question: {item["question"]}\nAnswer:'
  client=OpenAI(base_url='http://127.0.0.1:9999/v1',api_key='EMPTY',timeout=6000)
  error=None
  for attempt in range(a.max_query_retries+1):
   try:
    response=client.chat.completions.create(model='Qwen3.5-9B-AWQ-4bit',messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=4000,extra_body={'enable_thinking':False,'chat_template_kwargs':{'enable_thinking':False}});text=response.choices[0].message.content or '';answer=text.split('Answer:',1)[-1].strip() if 'Answer:' in text else text.strip();usage=response.usage
    row={'status':'success','query_id':item['id'],'question':item['question'],'answer':answer,'retrieved_passage_keys':keys,'retrieved_scores':[float(x) for x in scores[:10]],'retrieval':{'paths':paths,'entities':[(str(k),[float(v) for v in vs]) for k,vs in entities]},'resource':{'wall_seconds':time.perf_counter()-started,'llm_calls':attempt+1,'prompt_tokens':getattr(usage,'prompt_tokens',None),'completion_tokens':getattr(usage,'completion_tokens',None),'total_tokens':getattr(usage,'total_tokens',None),'context_characters':sum(map(len,passages))},'runtime_gold_access':'none'};atomic(result/f"{item['id']}.json",row);return item['id']
   except Exception as exc:
    error=exc
    if attempt<a.max_query_retries: time.sleep(2**attempt)
  atomic(out/'failed'/f"{item['id']}.json",{'status':'failed','query_id':item['id'],'error':repr(error),'attempts':a.max_query_retries+1});raise RuntimeError(f'query failed after retries: {item["id"]}: {error!r}')
 with ThreadPoolExecutor(max_workers=min(a.workers,len(pending) or 1)) as pool:
  it=iter(pending);futures={}
  for _ in range(min(a.workers,len(pending))):
   item=next(it,None)
   if item:futures[pool.submit(one,item)]=item
  complete=len(items)-len(pending)
  while futures:
   finished,_=wait(futures,return_when=FIRST_COMPLETED)
   for future in finished:
    futures.pop(future);qid=future.result();complete+=1;print(f'completed {complete}/{len(items)} {qid}',flush=True)
    item=next(it,None)
    if item:futures[pool.submit(one,item)]=item
 atomic(out/'closed.json',{'status':'closed','requested':len(items),'completed':sum(done(result/f"{x['id']}.json") for x in items),'runtime_gold_access':'none'})
if __name__=='__main__':main()
