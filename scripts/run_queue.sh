#!/usr/bin/env bash
# Train and evaluate experiments one after another on a single GPU
#   scripts/run_queue.sh gap_frozen_diff gap_ft_diff@1 ...   (names of configs/experiment/*.yaml, @seed optional)
# Seed 0 runs in runs/<experiment>, other seeds in runs/<experiment>_seed<seed>. Real test sets are evaluated
# both as captured (eval/) and resampled into the training camera (eval_canonical/).
set -uo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-.venv/bin/python}
REAL_SETS="real/panda-3cam_realsense real/panda-3cam_azure real/panda-3cam_kinect360 real/panda-orb"

for entry in "$@"; do
  experiment=${entry%@*}
  seed=0
  [[ $entry == *@* ]] && seed=${entry#*@}

  name=$experiment
  [ "$seed" != 0 ] && name=${experiment}_seed$seed
  run_dir=runs/$name
  mkdir -p "$run_dir"

  if [ ! -f "$run_dir/DONE" ]; then
    echo "== train $name $(date)"
    if ! $PYTHON -m posediff.train "experiment=$experiment" "name=$name" "train.seed=$seed" > "$run_dir/train.log" 2>&1; then
      echo "train $name failed, see $run_dir/train.log"
      continue
    fi
    touch "$run_dir/DONE"
  fi

  echo "== eval $name $(date)"
  $PYTHON -m posediff.evaluate --checkpoint "$run_dir/last.pt" > "$run_dir/eval.log" 2>&1 ||
    echo "eval $name failed, see $run_dir/eval.log"

  # shellcheck disable=SC2086
  $PYTHON -m posediff.evaluate --checkpoint "$run_dir/last.pt" --canonical-camera --test-sets $REAL_SETS \
    > "$run_dir/eval_canonical.log" 2>&1 ||
    echo "canonical eval $name failed, see $run_dir/eval_canonical.log"
done

echo "== queue finished $(date)"
