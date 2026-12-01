#!/usr/bin/env bash
# Train and evaluate experiments one after another on a single GPU.
#   scripts/run_queue.sh gap_frozen_diff gap_ft_diff ...   (names of configs/exp/*.yaml)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
for exp in "$@"; do
  mkdir -p runs/$exp
  if [ ! -f runs/$exp/DONE ]; then
    echo "== train $exp $(date)"
    $PY -m posediff.train configs/base.yaml configs/exp/$exp.yaml > runs/$exp/train.log 2>&1 || { echo "train $exp failed"; continue; }
    touch runs/$exp/DONE
  fi
  echo "== eval $exp $(date)"
  $PY -m posediff.evaluate runs/$exp/last.pt --max-frames 6000 > runs/$exp/eval.log 2>&1 || echo "eval $exp failed"
done
echo "== queue finished $(date)"
