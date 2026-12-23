#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
export MASK267_OUT="$PWD"
exec >> driver.log 2>&1
exec 9>> /runs/.ncbr-gpu.lock
flock -n 9
test ! -e metrics.jsonl
echo $$ > driver.pid
phase=prepare
trap 'rc=$?; printf "phase=%s exit=%s\n" "$phase" "$rc" > exit.txt' EXIT
export VERL_ROOT="$PWD/code" PYTHONPATH="$PWD/code" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline RAY_USAGE_STATS_ENABLED=0
export CACHE_ROOT=/tmp/q4repro-cache
export XDG_CACHE_HOME="$CACHE_ROOT/xdg" FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_extensions" TRITON_CACHE_DIR="$CACHE_ROOT/triton"
unset RAY_ADDRESS WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME
export VERL_FILE_LOGGER_PATH="$PWD/metrics.jsonl"
python3 code/setup.py
phase=preflight
python3 code/preflight.py
phase=training
python3 code/monitor.py 9>&- &
echo "Training from intervention S320"
python3 /workspace/h100/experiments/qwen3_4b_reproduction/run.py _child "$PWD/resolved_config.yaml" > train.log 2>&1
phase=verify
python3 code/verify.py
phase=eval
bash code/eval.sh
phase=complete
