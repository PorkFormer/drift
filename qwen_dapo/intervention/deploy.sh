#!/bin/bash
# Launch in the existing local training container. Requires a fresh branch name.
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:-dapo8k_s320_qwen3_1p7b_base_mask267_from300}
[[ $tag =~ ^dapo8k_s320_qwen3_1p7b_base_mask267_from300[a-zA-Z0-9_]*$ ]]
out="/runs/$tag"
docker exec h100-ncbr mkdir "$out"
docker exec h100-ncbr mkdir "$out/code"
tar -cf - *.py *.sh *.json | docker exec -i h100-ncbr tar -C "$out/code" -xf -
docker exec -d h100-ncbr bash "$out/code/run.sh"
