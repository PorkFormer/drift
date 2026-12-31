#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} && -c /dev/fuse ]] || exit 64
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/analysis" APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$PWD/../images/verl-vllm018-dev1.sif" python -u a100/tailmask/replay.py "runs/$SLURM_JOB_ID.json"
