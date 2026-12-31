#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
stage=$(mktemp -d "$root/runs/dasc-XXXXXXXX")
base=$(sed -n 's/^COMMIT = "\(.*\)"$/\1/p' a100/site.py)
git -C ../h100-training-plots archive "$base" verl experiments/qwen3_4b_reproduction/run.py | tar -x -C "$stage"
echo "$base" > "$stage/BASE"
git rev-parse HEAD > "$stage/DRIFT_HEAD"
mkdir -p "$stage"/{a100/dasc,a100/evidence,scripts,qwen_dapo/intervention}
cp a100/*.py "$stage/a100/"
cp a100/dasc/*.{py,patch} "$stage/a100/dasc/"
cp a100/evidence/checkpoint_inventory.csv "$stage/a100/evidence/"
cp qwen_dapo/intervention/guard267.py "$stage/qwen_dapo/intervention/"
cp scripts/dasc*.sh "$stage/scripts/"
cp analysis/dapo4_spectrum/results/joint.csv "$stage/vanilla.csv"
cd "$stage"
git apply a100/dasc/verl.patch
find . -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum > manifest.sha256
echo "$stage"
