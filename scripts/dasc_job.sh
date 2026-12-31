#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} && -c /dev/fuse ]]
cd "$SLURM_SUBMIT_DIR"
root=$PWD
stage=$(realpath "$1")
mode=$2
shift 2
job=$root/runs/$SLURM_JOB_ID
mkdir "$job"
ln -s "$stage" "$job/source"
(cd "$stage"; sha256sum --quiet -c manifest.sha256)
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$stage:$stage/verl:$stage/analysis:$root"
export APPTAINERENV_DRIFT_ROOT="$root" APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_WANDB_MODE=offline APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$(mktemp -d "/tmp/drift-$SLURM_JOB_ID-XXXXXXXX")
cache=$(mktemp -d "/dev/shm/drift-$SLURM_JOB_ID-XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export APPTAINERENV_SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION
export APPTAINERENV_MPLBACKEND=Agg APPTAINERENV_MPLCONFIGDIR="$cache/mpl"
export APPTAINERENV_TRITON_CACHE_DIR="$cache/triton" APPTAINERENV_VLLM_CACHE_ROOT="$cache/vllm" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
cd "$job"
cmd=(/fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1)
img="$HOME/rlvr/images/verl-vllm018-dev1.sif"
if [[ $mode == cpu ]]; then
  "${cmd[@]}" "$img" python -c 'from a100.dasc.launch import prepare,Path; prepare(Path.cwd(),"dasc",180); print("CONFIG_PASS")'
  "${cmd[@]}" "$img" torchrun --standalone --nproc-per-node=3 -m a100.dasc.test cpu
  exit
fi
[[ $node == gsn20 && $SLURM_JOB_PARTITION == gpu5 ]]
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > hardware.csv
cat hardware.csv
[[ $(grep -c 'NVIDIA A800-SXM4-80GB, 81920' hardware.csv) == 8 ]]
cmd+=(--nv "$img")
quota_loop() {
  while true; do
    lfs quota -u "$USER" /fs1 | awk '$1=="/fs1"{print int(($4-$2)/1048576)}' > quota.tmp
    test -s quota.tmp && mv quota.tmp quota
    sleep 60
  done
}
quota_loop &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true; rm -rf -- "$cache"' EXIT
mkdir test
(cd test; "${cmd[@]}" torchrun --standalone --nproc-per-node=8 -m a100.dasc.test gpu)
"${cmd[@]}" python -m a100.dasc.launch "$mode"
