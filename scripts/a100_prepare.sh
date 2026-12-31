#!/bin/bash
# Called on the host, before entering the container. No edits to the checkout.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:?fresh absolute destination required}
[[ $dest = /* ]]
cd "$root"
tree="$(dirname "$root")/h100-training-plots"
commit=$(sed -n 's/^COMMIT = "\(.*\)"$/\1/p' a100/site.py)
[[ $commit =~ ^[0-9a-f]{40}$ ]]
mkdir "$dest"
git -C "$tree" archive "$commit" verl experiments/qwen3_4b_reproduction/run.py | tar -x -C "$dest"
(cd "$dest"; git apply --check "$root/a100/verl.patch"; git apply "$root/a100/verl.patch")
printf '%s\n' "$commit" > "$dest/BASE"
git rev-parse HEAD > "$dest/DRIFT_HEAD"
sha256sum a100/*.py a100/*.csv a100/*.patch a100/tests/*.py a100/evidence/checkpoint_inventory.csv scripts/a100*.sh analysis/{panel,common,worker,modules,protocol,math_dapo}.py analysis/protocol.lock.json > "$dest/manifest.sha256"
mkdir -p "$dest/qwen_dapo/intervention"
cp qwen_dapo/intervention/guard267.py "$dest/qwen_dapo/intervention/"
sha256sum qwen_dapo/intervention/guard267.py >> "$dest/manifest.sha256"
cp -r a100 analysis "$dest/"
mkdir "$dest/scripts"
cp scripts/a100*.sh "$dest/scripts/"
(cd "$dest"; sha256sum --check --quiet manifest.sha256)
