#!/bin/bash
# Package the same four extension modules as the fixed L2 run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
pack=$(mktemp -d "$PWD/runs/fixed-l2-XXXXXXXX")
cp a100/tailmask/{quality,ladder,stability,train_tail}.py "$pack/"
(cd "$pack"; sha256sum *.py > manifest)
echo "$pack"
