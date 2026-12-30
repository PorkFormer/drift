#!/bin/bash
set -euo pipefail
[[ $(hostname -s) == gsn20 && -n ${SLURM_JOB_ID:-} ]] || exit 64
cd "$SLURM_SUBMIT_DIR"
if [[ -e runs/$1/STOP_EXPERIMENT ]]; then echo "Tail Mask paused by user"; exit 64; fi
test -s "runs/$1/completed.json"
stage=$(realpath runs/4140932/source)
(cd "$stage"; sha256sum -c --quiet manifest.sha256)
job="$PWD/runs/$SLURM_JOB_ID"
mkdir "$job"
ln -s "$stage" "$job/source"
cp "runs/$1/quality.py" a100/tailmask/report.py "$job/"
(cd "$job"; sha256sum quality.py report.py > extension.sha256)
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$stage/verl:$stage:$stage/analysis:$job:$PWD"
export APPTAINERENV_DRIFT_ROOT=$PWD APPTAINERENV_DRIFT_TARGET=gsn20 APPTAINERENV_SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_WANDB_MODE=offline APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export TMPDIR=$(mktemp -d "/dev/shm/drift-$SLURM_JOB_ID-XXXXXXXX")
export APPTAINERENV_TRITON_CACHE_DIR="$TMPDIR/triton" APPTAINERENV_VLLM_CACHE_ROOT="$TMPDIR/vllm" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
cd "$job"
trap 'rm -rf -- "$TMPDIR"' EXIT
export APPTAINERENV_VLLM_ENABLE_V1_MULTIPROCESSING=0
/fs1/software/apptainer/1.3.6/bin/apptainer exec --nv --bind /fs1:/fs1,"$TMPDIR":/tmp "$HOME/rlvr/images/verl-vllm018-dev1.sif" bash -ec 'python -m a100.evaluate "$DRIFT_ROOT/runs/$1/checkpoints/global_step_200" && python report.py "$1"' _ "$1"
