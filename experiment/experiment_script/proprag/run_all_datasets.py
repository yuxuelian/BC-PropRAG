#!/usr/bin/env python3
"""Sequential multi-dataset orchestrator for the dataset-local PropRAG runner.

Each dataset runs in a separate child process.  Consequently the child holding
one sealed index exits before the next dataset starts; indexes never coexist in
one process.  The child runner remains the only owner of its per-item recovery.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATASETS=('hotpotqa','musique','two_wiki')
RUNNER=Path(__file__).with_name('run_end_to_end.py')

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--output-root',type=Path,required=True,help='new experiment-owned root; each dataset writes <root>/<dataset>/')
 ap.add_argument('--limit',type=int,required=True,choices=(1,10,100,1000))
 ap.add_argument('--workers',type=int,default=5)
 ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS),help='ordered subset; default is all three canonical datasets')
 ap.add_argument('--resume-from-root',type=Path,default=None,help='optional root containing compatible closed prefix directories named by dataset')
 ap.add_argument('--dry-run',action='store_true')
 a=ap.parse_args()
 if a.workers<1:raise SystemExit('workers must be positive')
 out=a.output_root.resolve(); owner=(ROOT/'experiment/experiment_results').resolve()
 if owner not in out.parents:raise SystemExit(f'output root must be under {owner}')
 selected=tuple(a.datasets)
 if len(set(selected))!=len(selected):raise SystemExit('datasets must be unique and ordered')
 plan={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'datasets':list(selected),'limit':a.limit,'workers':a.workers,'topology':'sequential_child_processes; one_dataset_local_shared_read_only_index_per_child','output_root':str(out),'resume_from_root':str(a.resume_from_root.resolve()) if a.resume_from_root else None,'dry_run':a.dry_run}
 if not a.dry_run:out.mkdir(parents=True,exist_ok=True);(out/'orchestrator-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 for dataset in selected:
  dataset_out=out/dataset
  command=[sys.executable,str(RUNNER),'--dataset',dataset,'--limit',str(a.limit),'--workers',str(a.workers),'--output-dir',str(dataset_out)]
  if a.resume_from_root is not None:
   prefix=(a.resume_from_root/dataset).resolve()
   if prefix.exists():command.extend(['--resume-from',str(prefix)])
  print('DATASET_START',dataset,json.dumps(command),flush=True)
  if a.dry_run:continue
  env=dict(os.environ);env['PYTHONPATH']=str(ROOT)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
  completed=subprocess.run(command,cwd=ROOT,env=env)
  if completed.returncode!=0:raise SystemExit(f'dataset failed; sequential execution stopped: {dataset} (exit {completed.returncode})')
  print('DATASET_COMPLETE',dataset,flush=True)
 print('SEQUENTIAL_ORCHESTRATION_COMPLETE',','.join(selected),flush=True)
if __name__=='__main__':main()
