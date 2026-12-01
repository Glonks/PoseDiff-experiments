#!/usr/bin/env bash
# Train and evaluate experiments one after another on a single GPU
#   scripts/run_queue.sh gap_frozen_diff gap_ft_diff ...   (names of configs/experiment/*.yaml)
set -uo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-.venv/bin/python}

for experiment in "$@"; do
  mkdir -p "runs/$experiment"

  if [ ! -f "runs/$experiment/DONE" ]; then
    echo "== train $experiment $(date)"
    if ! $PYTHON -m posediff.train "experiment=$experiment" > "runs/$experiment/train.log" 2>&1; then
      echo "train $experiment failed, see runs/$experiment/train.log"
      continue
    fi
    touch "runs/$experiment/DONE"
  fi

  echo "== eval $experiment $(date)"
  $PYTHON -m posediff.evaluate --checkpoint "runs/$experiment/last.pt" > "runs/$experiment/eval.log" 2>&1 ||
    echo "eval $experiment failed, see runs/$experiment/eval.log"
done

echo "== queue finished $(date)"
