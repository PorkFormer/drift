#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=/runs/dapo8k_s400_qwen3_1p7b_base_mask267_from320
docker exec h100-ncbr mkdir "$out"
docker exec h100-ncbr mkdir "$out/code"
tar -cf - compare.py evaluate.py monitor.py progress.py setup.py verify.py run.sh baselines.json | docker exec -i h100-ncbr tar -C "$out/code" -xf -
docker exec -d h100-ncbr bash "$out/code/run.sh"
