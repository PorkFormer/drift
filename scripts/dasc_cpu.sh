#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} ]]
cd "$SLURM_SUBMIT_DIR"
export DRIFT_ROOT=$PWD
stage=$(realpath "$1")
mkdir "runs/$SLURM_JOB_ID"
cd "runs/$SLURM_JOB_ID"
ln -s "$stage" source
export PYTHONPATH="$stage" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=$HOME/miniconda3/envs/lf/bin/python
"$py" -c 'from a100.dasc.launch import prepare,Path; prepare(Path.cwd(),"dasc",180); print("CONFIG_PASS")'
"$py" -m torch.distributed.run --standalone --nproc-per-node=3 -m a100.dasc.test cpu
