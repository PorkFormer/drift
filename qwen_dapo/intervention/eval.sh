set -eu
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
mkdir evaluation
cd evaluation
CUDA_VISIBLE_DEVICES=0 python3 ../code/evaluate.py raw > raw.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 python3 ../code/evaluate.py masked > masked.log 2>&1 &
b=$!
wait "$a"
wait "$b"
python3 ../code/compare.py
