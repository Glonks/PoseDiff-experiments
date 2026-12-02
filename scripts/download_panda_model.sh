#!/usr/bin/env bash
# The Franka Panda model of MuJoCo Menagerie (Apache-2.0), for scripts/render_video.py
#   scripts/download_panda_model.sh [target directory, default ~/assets]
set -euo pipefail
target=${1:-$HOME/assets}
mkdir -p "$target"
cd "$target"

if [ ! -d mujoco_menagerie ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
  git -C mujoco_menagerie sparse-checkout set franka_emika_panda
fi

echo "$target/mujoco_menagerie/franka_emika_panda/panda.xml"
