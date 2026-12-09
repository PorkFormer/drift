#!/usr/bin/env bash
set -euo pipefail
analysis=$(cd "$(dirname "$0")/../analysis" && pwd)
case "${1:-}" in
  0) conditions=(E0B0W0 E0B0W1 E1B0W0 E1B0W1 G-Early G-Middle G-Late);;
  1) conditions=(E1B1W1 E1B1W0 E0B1W1 E0B1W0 D-Early D-Middle D-Late);;
  *) echo "Usage: $0 {0|1}" >&2; exit 2;;
esac
export VLLM_ENABLE_V1_MULTIPROCESSING=0
for condition in "${conditions[@]}"; do
    python "$analysis/worker.py" "$condition"
done
