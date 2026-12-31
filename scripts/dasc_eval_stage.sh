#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$(mktemp -d "$PWD/runs/dasc-eval-XXXXXXXX")
mkdir -p "$stage"/{a100/evidence,analysis,scripts}
cp a100/*.py "$stage/a100/"
cp a100/evidence/checkpoint_inventory.csv "$stage/a100/evidence/"
cp analysis/{worker,common,modules,protocol,panel,math_dapo}.py analysis/protocol.lock.json "$stage/analysis/"
cp runs/4154481/source/BASE "$stage/"
cp scripts/dasc_eval*.sh "$stage/scripts/"
# DASC saves the controller EMA per rank under its own name.
sed -i 's/f"filter_state_rank_{rank}.pt"/f"dasc_rank_{rank}.pt"/' "$stage/a100/train.py"
(cd "$stage"; sha256sum BASE a100/*.py a100/evidence/*.csv analysis/* scripts/* > manifest.sha256)
echo "$stage"
