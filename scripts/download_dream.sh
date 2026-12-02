#!/usr/bin/env bash
# Download the Franka Panda subsets of the DREAM dataset (Lee et al., ICRA 2020).
# Source: https://github.com/NVlabs/DREAM/blob/master/data/DOWNLOAD.sh
#
# Usage: scripts/download_dream.sh <data_root> [subset ...]
# Subsets: synth_train synth_test_dr synth_test_photo real_azure real_kinect real_realsense real_orb
# With no subsets given, everything Panda-related is downloaded (~11 GB).
set -euo pipefail

root="${1:?usage: download_dream.sh <data_root> [subset ...]}"
shift || true

declare -A ids=(
  [synth_train]=1ZXzseMa7aMIKxK4BNH2gacmm3_XGJvxm       # 8 GB
  [synth_test_dr]=1tOzfzlRhUbRO-QkzPHvj-IOPFuSIts-R     # 450 MB
  [synth_test_photo]=11pK1BqfQkzVnTjyQHVRZ6ZkX4oyxbEQP  # 190 MB
  [real_azure]=10Tpx8jAfzP6g44WXfvjlVywbIlxZ4BRx        # 368 MB
  [real_kinect]=14TJ9o9QOdb25zlZ3onsOJlSb7-tGrvKz       # 295 MB
  [real_realsense]=1FFAFpJFwzsjD83S9-Y1ODwDWiWlh1X6P    # 343 MB
  [real_orb]=1kL7Goibx4lwKQoO-UQ4gm94f_XdEKTUZ          # 2 GB
)

subsets=("$@")
if [ ${#subsets[@]} -eq 0 ]; then
  subsets=(synth_test_dr synth_test_photo real_azure real_kinect real_realsense real_orb synth_train)
fi

mkdir -p "$root/archives"
for s in "${subsets[@]}"; do
  id="${ids[$s]:?unknown subset $s}"
  case "$s" in synth_*) dest="$root/synthetic" ;; *) dest="$root/real" ;; esac
  mkdir -p "$dest"
  archive="$root/archives/$s.zip"
  if [ ! -s "$archive" ]; then
    echo ">> downloading $s"
    gdown --continue -O "$archive" "$id"
  fi
  echo ">> extracting $s"
  case "$(file -b "$archive")" in
    *Zip*) unzip -q -n "$archive" -d "$dest" ;;
    *gzip*|*tar*) tar -xf "$archive" -C "$dest" ;;
    *) echo "unknown archive type for $archive: $(file -b "$archive")"; exit 1 ;;
  esac
  # Some archives wrap the set in an extra directory of the same name (<set>/<set>/...): flatten it.
  for d in "$dest"/*/; do
    inner="$d$(basename "$d")"
    if [ -d "$inner" ]; then
      find "$inner" -mindepth 1 -maxdepth 1 -exec mv -n {} "$d" \;
      rmdir "$inner"
    fi
  done
done
echo ">> done"; ls "$root"/real "$root"/synthetic
