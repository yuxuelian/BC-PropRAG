#!/usr/bin/env bash
# PropRAG 4B baseline full queue: reuse audited smoke-100 prefix, run suffix only.
set -euo pipefail
ROOT=/home/kaibo/2t-home/all-paper/BG-HippoRAG2
cd "$ROOT/baseline/PropRAG"
PY=/home/kaibo/2t-home/miniconda3/envs/prop-rag/bin/python
for ds in "$@"; do
  out="experiment/experiment_results/ch5-4b-baselines/PropRAG/$ds/full"
  prefix="experiment/experiment_results/ch5-4b-baselines/PropRAG/$ds/smoke-100"
  if [[ -f "$out/run-manifest.json" ]] && grep -q '"status": "complete"' "$out/run-manifest.json"; then echo "skip $ds"; continue; fi
  test -d "$prefix/items" || { echo "missing prefix $ds" >&2; exit 1; }
  echo "=== PropRAG full $ds ==="
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" experiment/experiment_script/run_aligned_4b.py \
    --dataset "$ds" --stage full --output "$out" \
    --k-from "$ROOT/BG-HippoRAG2-code/experiment/results/ch5-4b-v1/$ds/dense-egr/full" \
    --reuse-prefix "$prefix" --workers 10
done
echo "proprag 4b full queue complete"
