#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} ]] || exit 64
root=${SLURM_SUBMIT_DIR:?}
cd "$root"
test -c /dev/fuse || { echo "Missing /dev/fuse on $node"; exit 1; }
base=$(dirname "$root")
export PATH="$base/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
job="$root/runs/$SLURM_JOB_ID"
mkdir -p "$job"
if [[ $1 != inventory ]]; then
    src=${DRIFT_STAGE:?run scripts/a100_submit.sh from the login node}
    ln -s "$src" "$job/source"
    export APPTAINERENV_DRIFT_ROOT="$root"
fi
export TMPDIR="/tmp/drift-$SLURM_JOB_ID"
if [[ ${DRIFT_TARGET:-} == gsn20 && $1 == train ]]; then
    [[ $node == gsn20 && $SLURM_JOB_PARTITION == gpu5 ]] || exit 64
    export APPTAINERENV_DRIFT_TARGET=gsn20
    export APPTAINERENV_SLURM_JOB_PARTITION="$SLURM_JOB_PARTITION"
    TMPDIR=$(mktemp -d "/tmp/drift-$SLURM_JOB_ID-XXXXXXXX")
    trap 'rm -rf -- "$TMPDIR/triton" "$TMPDIR/vllm" "$TMPDIR/inductor"' EXIT
else
    mkdir -p "$TMPDIR"
fi
export APPTAINERENV_PYTHONPATH="$job/source/verl:$job/source:$job/source/analysis:$root"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=1
export APPTAINERENV_WANDB_MODE=offline APPTAINERENV_PYTHONUNBUFFERED=1
args=()
if [[ $1 != roundtrip && $1 != eval-smoke && $1 != compare && $1 != fsdp-cpu && $1 != cpu && $1 != inventory ]]; then
    unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
    export APPTAINERENV_TRITON_CACHE_DIR="$TMPDIR/triton" APPTAINERENV_VLLM_CACHE_ROOT="$TMPDIR/vllm"
    export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
    : "${CUDA_VISIBLE_DEVICES:?scheduler GPU visibility required}"
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
    args+=(--nv)
fi
echo "node=$node job=$SLURM_JOB_ID mode=$1"
cd "$job"
/fs1/software/apptainer/1.3.6/bin/apptainer exec "${args[@]}" --bind /fs1:/fs1 "$base/images/verl-vllm018-dev1.sif" bash "${DRIFT_STAGE:-$root}/scripts/a100_inside.sh" "$@"
