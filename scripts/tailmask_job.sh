#!/bin/bash
set -euo pipefail
[[ $(hostname -s) == gsn20 && -n ${SLURM_JOB_ID:-} ]] || exit 64
cd "$SLURM_SUBMIT_DIR"
if [[ -e a100/tailmask/STOP_LADDER ]]; then echo "Tail Mask paused by user"; exit 64; fi
stage=$(realpath runs/4140932/source)
(cd "$stage"; sha256sum -c --quiet manifest.sha256)
job="$PWD/runs/$SLURM_JOB_ID"
mkdir "$job"
ln -s "$stage" "$job/source"
cp a100/tailmask/{quality,train_tail,ladder,checks}.py "$job/"
mkdir "$job/a100"
cp "$stage"/a100/*.py "$stage/a100/update_metrics_columns.csv" "$job/a100/"
ln -s "$stage/a100/evidence" "$job/a100/evidence"
sed -i '/^def restore(engine, path):/,/^def first_batch(loader, size):/c\def restore(engine, path):\n    from ladder import fresh_restore\n    fresh_restore(engine,path)\n\ndef first_batch(loader, size):' "$job/a100/runtime.py"
printf '\n    from ladder import decide\n    decide(root,step)\n' >> "$job/a100/runtime.py"
(cd "$job"; sha256sum quality.py train_tail.py ladder.py checks.py a100/runtime.py > extension.sha256)
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$job:$stage/verl:$stage:$stage/analysis:$PWD"
export APPTAINERENV_DRIFT_ROOT=$PWD APPTAINERENV_DRIFT_TARGET=gsn20 APPTAINERENV_SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1 APPTAINERENV_OMP_NUM_THREADS=2
export APPTAINERENV_WANDB_MODE=offline APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export TMPDIR=$(mktemp -d "/dev/shm/drift-$SLURM_JOB_ID-XXXXXXXX")
export APPTAINERENV_TRITON_CACHE_DIR="$TMPDIR/triton" APPTAINERENV_VLLM_CACHE_ROOT="$TMPDIR/vllm" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
cd "$job"
trap 'rm -rf -- "$TMPDIR"' EXIT
/fs1/software/apptainer/1.3.6/bin/apptainer exec --nv --bind /fs1:/fs1,"$TMPDIR":/tmp "$HOME/rlvr/images/verl-vllm018-dev1.sif" bash -ec 'python -u checks.py && python -u train_tail.py'
