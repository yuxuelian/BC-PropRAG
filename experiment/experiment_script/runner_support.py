"""Shared sealed-index loading helpers for PropRAG experiments."""
from __future__ import annotations
import hashlib,json
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATASETS=('hotpotqa','musique','two_wiki')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p): return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def atomic(path,payload):
 def encode(value):
  if hasattr(value,'item'): return value.item()
  if hasattr(value,'tolist'): return value.tolist()
  raise TypeError(f'not JSON serializable: {type(value).__name__}')
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=encode)+'\n',encoding='utf8');tmp.replace(path)
def paths(dataset):
 root=ROOT/'experiment/shared/02_indexs'/dataset; seal=json.loads((root/'SEALED.json').read_text()); work=root/seal['index_root']
 report=json.loads((root/'index_build_report.json').read_text())
 binding=report.get('source_binding',{})
 if binding.get('schema')!='bg-openie-source-v1' or binding.get('dataset')!=dataset: raise ValueError('invalid BG source binding')
 source_openie,source_seal=Path(binding['source_openie']),Path(binding['source_seal'])
 if not source_openie.exists() and not source_seal.exists():
  archive=ROOT.parent/'BG-HippoRAG2-code/experiment/sder-rag/shared/archive-index-v2'/dataset
  source_openie=archive/source_openie.parent.name/source_openie.name
  source_seal=archive/source_seal.name
 if sha(source_openie)!=binding['source_openie_sha256'] or sha(source_seal)!=binding['source_seal_sha256']: raise ValueError('BG source fingerprint mismatch')
 if sha(root/'index_build_report.json')!=seal['build_report_sha256']: raise ValueError('build report checksum mismatch')
 for rel,digest in seal['files'].items():
  path=root/rel
  if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or path.stat().st_mode & 0o222 or sha(path)!=digest: raise ValueError(f'invalid sealed artifact: {rel}')
 return root,work,seal
def index_fingerprint(dataset):
 root,_,seal=paths(dataset); return {'sealed_sha256':sha(root/'SEALED.json'),'build_report_sha256':sha(root/'index_build_report.json'),'files':seal['files']}
def runtime_items(dataset,limit):
 if limit not in (1,10,100,1000): raise ValueError('limit must be 1, 10, 100, or 1000')
 items=[{'id':r['id'],'question':r['question']} for r in rows(ROOT/'experiment/shared/00_1000_query'/f'{dataset}.jsonl')[:limit]]
 if len(items)!=limit or len({x['id'] for x in items})!=len(items): raise ValueError('invalid runtime selection')
 return items
def load_rag(dataset):
 import sys,os
 # BaseLLM constructs a default config before receiving the explicit local
 # config; supply a non-secret placeholder without reading provider keys.
 os.environ.setdefault('OPENAI_API_KEY','EMPTY')
 sys.path.insert(0,str(ROOT))
 from src.proprag.PropRAG import PropRAG
 from src.proprag.utils.config_utils import BaseConfig
 from src.proprag.utils.misc_utils import compute_mdhash_id
 root,work,_=paths(dataset)
 cfg=BaseConfig(save_dir=str(root),dataset=None,llm_name='Qwen3.5-9B-AWQ-4bit',llm_base_url='http://127.0.0.1:9999/v1',embedding_model_name='bge-m3',embedding_base_url='http://127.0.0.1:12001/v1',embedding_api_key='EMPTY',embedding_dim=1024,embedding_batch_size=64,embedding_return_as_normalized=True,synonymy_edge_topk=16,synonymy_edge_sim_threshold=.8,force_index_from_scratch=False,save_openie=False,use_propositions=True,beam_width=4,max_path_length=3,second_stage_filter_k=40,retrieval_top_k=20,qa_top_k=10)
 cfg.api_key='EMPTY'; rag=PropRAG(global_config=cfg)
 if Path(rag.working_dir)!=work: raise RuntimeError(f'index path mismatch: {rag.working_dir}')
 docs=json.loads((root/'openie_results_prop_rag_shared.json').read_text())['docs']; rag.openie_info=docs
 rag.chunk_propositions={compute_mdhash_id(d['passage'],'chunk-'):d['propositions'] for d in docs}
 rag.proposition_to_passages=defaultdict(set);rag.proposition_to_entities_map={}
 for d in docs:
  ck=compute_mdhash_id(d['passage'],'chunk-')
  for prop in d['propositions']:
   pk=compute_mdhash_id(prop['text'],'proposition-'); rag.proposition_to_passages[pk].add(ck);rag.proposition_to_entities_map[pk]=prop['entities']
 rag.prepare_retrieval_objects();return rag
