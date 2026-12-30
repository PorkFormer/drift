#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
mode=${1:-radius}
[[ $mode == radius || $mode == direction10 ]]
stage=$(mktemp -d "$root/runs/$mode-XXXXXXXX")
frozen=$(realpath runs/4140932/source)
(cd "$frozen"; sha256sum -c --quiet manifest.sha256)
base=$(cat "$frozen/BASE")
git -C ../h100-training-plots archive "$base" verl experiments/qwen3_4b_reproduction/run.py | tar -x -C "$stage"
mkdir -p "$stage"/{a100/dasc,a100/tailmask,scripts}
cp "$frozen"/{BASE,DRIFT_HEAD} "$stage/"
cp -r "$frozen"/{analysis,qwen_dapo} "$stage/"
cp "$frozen"/a100/*.py "$frozen"/a100/update_metrics_columns.csv "$stage/a100/"
cp -r "$frozen/a100/evidence" "$stage/a100/"
cp -r a100/radius "$stage/a100/"
cp a100/dasc/{__init__,core,shards}.py "$stage/a100/dasc/"
cp a100/tailmask/{ladder,quality}.py "$stage/a100/tailmask/"
cp scripts/radius*.sh "$stage/scripts/"
cp a100/l2_dac/vanilla_181_200.csv "$stage/historical.csv"
# Exclude the entire dual EOS sampling patch. Keep the original agent loop.
sed '/^--- a\/verl\/verl\/experimental\/agent_loop\/agent_loop.py/,$d' "$frozen/a100/verl.patch" > "$stage/a100/verl.patch"
cd "$stage"
git apply a100/verl.patch
sed -i 's/from .adapter import Adapter/from .radius.project import RadiusAdapter as Adapter/
  /^def restore(engine, path):/,/^def first_batch(loader, size):/c\def restore(engine, path):\n    from .tailmask.ladder import fresh_restore\n    fresh_restore(engine, path)\n\ndef first_batch(loader, size):' a100/runtime.py
printf '\n    from .radius.metrics import record as log_stability\n    log_stability(root, step, metrics)\n' >> a100/runtime.py
if [[ $mode == direction10 ]]; then
  touch DIRECTION
  sed -i 's/from .radius.project import RadiusAdapter as Adapter/from .radius.direction import DirectionAdapter as Adapter/' a100/runtime.py
fi
cmp verl/verl/experimental/agent_loop/agent_loop.py <(git -C "$root/../h100-training-plots" show "$base:verl/verl/experimental/agent_loop/agent_loop.py")
find . -type f ! -path './manifest.sha256' ! -path '*/__pycache__/*' -printf '%P\0' | sort -z | xargs -0 sha256sum > manifest.sha256
echo "$stage"
