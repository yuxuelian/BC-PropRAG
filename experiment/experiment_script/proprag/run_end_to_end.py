#!/usr/bin/env python3
"""Dataset-local, resumable, Gold-blind PropRAG retrieval and QA runner."""
from __future__ import annotations
import argparse,hashlib,json,time
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from pathlib import Path
from openai import OpenAI
from runner_support import ROOT,DATASETS,atomic,index_fingerprint,load_rag,runtime_items

def done(p):
 try:return json.loads(p.read_text()).get('status')=='success'
 except:return False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=DATASETS,required=True);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--limit',type=int,required=True,choices=(1,10,100,1000));ap.add_argument('--workers',type=int,default=5);a=ap.parse_args()
 if a.workers<1:raise SystemExit('workers must be positive')
 out=a.output_dir.resolve();owner=(ROOT/'experiment/experiment_results/proprag-main-2026-10-10').resolve()
 if owner not in out.parents:raise SystemExit(f'output must be under {owner}')
 items=runtime_items(a.dataset,a.limit);result=out/'items';result.mkdir(parents=True,exist_ok=True)
 atomic(out/'run-manifest.json',{'schema_version':2,'dataset':a.dataset,'limit':a.limit,'workers':a.workers,'topology':'one_dataset_local_shared_read_only_rag_index; worker_local_beam_search_and_openai_client','runtime_gold_access':'none','index_fingerprint':index_fingerprint(a.dataset),'generation':{'endpoint':'http://127.0.0.1:9999/v1','model':'Qwen3.5-9B-AWQ-4bit','temperature':0,'max_tokens':4000,'enable_thinking':False},'ordered_ids_sha256':hashlib.sha256('\n'.join(x['id'] for x in items).encode()).hexdigest()})
 pending=[x for x in items if not done(result/f"{x['id']}.json")];print(f'pending={len(pending)}/{len(items)} workers={a.workers}',flush=True)
 # Exactly one dataset-local RAG/index. Query-local beam finder state is created
 # inside PropRAG.graph_search_with_proposition_entities for each worker task.
 rag=load_rag(a.dataset)
 def one(item):
  started=time.perf_counter();ids,scores,paths,entities,_=rag.graph_search_with_proposition_entities(item['question'],link_top_k=rag.global_config.linking_top_k,passage_node_weight=rag.global_config.passage_node_weight,two_stage_processing=True,focus_top_k=50)
  keys=[rag.passage_node_keys[int(i)] for i in ids[:10]];passages=[rag.chunk_embedding_store.get_row(k)['content'] for k in keys]
  prompt='Use the following retrieved Wikipedia passages to answer the question. Return only `Answer: <concise answer>`.\n\n'+''.join(f'Wikipedia Title: {p}\n\n' for p in passages)+f'Question: {item["question"]}\nAnswer:'
  client=OpenAI(base_url='http://127.0.0.1:9999/v1',api_key='EMPTY',timeout=6000)
  response=client.chat.completions.create(model='Qwen3.5-9B-AWQ-4bit',messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=4000,extra_body={'enable_thinking':False,'chat_template_kwargs':{'enable_thinking':False}});text=response.choices[0].message.content or '';answer=text.split('Answer:',1)[-1].strip() if 'Answer:' in text else text.strip();usage=response.usage
  row={'status':'success','query_id':item['id'],'question':item['question'],'answer':answer,'retrieved_passage_keys':keys,'retrieved_scores':[float(x) for x in scores[:10]],'retrieval':{'paths':paths,'entities':[(str(k),[float(v) for v in vs]) for k,vs in entities]},'resource':{'wall_seconds':time.perf_counter()-started,'llm_calls':1,'prompt_tokens':getattr(usage,'prompt_tokens',None),'completion_tokens':getattr(usage,'completion_tokens',None),'total_tokens':getattr(usage,'total_tokens',None),'context_characters':sum(map(len,passages))},'runtime_gold_access':'none'};atomic(result/f"{item['id']}.json",row);return item['id']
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
