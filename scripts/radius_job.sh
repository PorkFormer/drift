#!/bin/bash
set -euo pipefail
[[ $(hostname -s) == gsn20 && -n ${SLURM_JOB_ID:-} ]] || exit 64
cd "$SLURM_SUBMIT_DIR"
root=$PWD
pack=$(realpath "$1")
mode=$2
[[ ! -e "$pack/STOP_EXPERIMENT" && ! -e runs/4164797/STOP_EXPERIMENT ]]
(cd "$pack"; sha256sum --quiet -c manifest.sha256)
stage=$pack
if [[ $mode == eval ]]; then
  train="$root/runs/$3"
  [[ -s "$train/completed.json" && ! -e "$train/STOP_EXPERIMENT" ]]
  stage=$(realpath runs/4140932/source)
  (cd "$stage"; sha256sum --quiet -c manifest.sha256)
elif [[ $mode == train ]]; then
  [[ -s runs/4164797/completed.json && -s runs/4164801/effect.json ]]
  need=550
  if [[ -e "$pack/DIRECTION" ]]; then
    [[ ! -e runs/4168621/STOP_EXPERIMENT ]]
    if [[ -e "$pack/EARLY175" ]]; then
      [[ -s runs/4168621/s175_switch.json && -s runs/4168621/s175_verified.json ]]
    else
      [[ -s runs/4168621/completed.json && -s runs/4168622/effect.json ]]
    fi
    need=290
  fi
  lfs quota -u "$USER" /fs1 | awk -v need="$need" '$1=="/fs1" && $4-$2>need*1024*1024 {ok=1} END {exit !ok}'
else
  exit 2
fi
job="$root/runs/$SLURM_JOB_ID"
mkdir "$job"
ln -s "$stage" "$job/source"
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$stage/verl:$stage:$stage/analysis:$root"
export APPTAINERENV_DRIFT_ROOT=$root APPTAINERENV_DRIFT_TARGET=gsn20 APPTAINERENV_SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_WANDB_MODE=offline APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export TMPDIR=$(mktemp -d "/dev/shm/radius-$SLURM_JOB_ID-XXXXXXXX")
export APPTAINERENV_TRITON_CACHE_DIR="$TMPDIR/triton" APPTAINERENV_VLLM_CACHE_ROOT="$TMPDIR/vllm" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
cd "$job"
trap 'rm -rf -- "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > hardware.csv
[[ $(grep -c 'NVIDIA A800-SXM4-80GB, 81920' hardware.csv) == 8 ]]
cmd=(/fs1/software/apptainer/1.3.6/bin/apptainer exec --nv --bind /fs1:/fs1,"$TMPDIR":/tmp "$HOME/rlvr/images/verl-vllm018-dev1.sif")
if [[ $mode == train ]]; then
  "${cmd[@]}" python -u -m a100.radius.launch
  "${cmd[@]}" python -u -m a100.radius.verify "$job/checkpoints/global_step_200" | tee reload.log
else
  grep -q RELOAD_PASS "$train/reload.log"
  export APPTAINERENV_VLLM_ENABLE_V1_MULTIPROCESSING=0
  "${cmd[@]}" python -m a100.evaluate "$train/checkpoints/global_step_200"
  "${cmd[@]}" python "$pack/a100/radius/report.py" "$3"
fi
