#!/bin/bash
set -euo pipefail
[[ $(hostname -s) == gsn20 && -n ${SLURM_JOB_ID:-} ]]
export PATH=$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH
export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_DRIFT_ROOT=$PWD
exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --env PYTHONPATH="${TEST_PATH:-$PWD}" --bind /fs1:/fs1 "$HOME/rlvr/images/verl-vllm018-dev1.sif" "$@"
