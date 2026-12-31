#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node != th-hpc4-ln[01] && -n ${SLURM_JOB_ID:-} ]] || exit 64
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_OMP_NUM_THREADS=8 APPTAINERENV_MPLBACKEND=Agg
export APPTAINERENV_MPLCONFIGDIR="/tmp/mpl-$SLURM_JOB_ID"
export APPTAINERENV_PYTHONPATH="$PWD:$PWD/analysis"
if [[ -n ${V2_DIR:-} ]]; then
    sha256sum -c --quiet "$V2_DIR/controller.sha256"
    export APPTAINERENV_DRIFT_ROOT="$PWD"
    export APPTAINERENV_PYTHONPATH="$V2_DIR/source:$V2_DIR/source/analysis"
    cd "$V2_DIR/source"
fi
args=()
if [[ $1 == overview ]]; then
    for run in "${@:2}"; do
        job=$(basename "$run")
        [[ $job =~ ^[0-9]+$ ]] || exit 64
        sacct -XnP -j "$job" -o State,ElapsedRaw,AllocTRES > "a100/results_s150_s200/$job.accounting"
    done
fi
if [[ $1 == row-energy ]]; then
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m analysis.unmapped_energy
fi
if [[ $1 == prompt-audit ]]; then
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m analysis.prompt_audit
fi
if [[ $1 == trajectory-audit ]]; then
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m analysis.trajectory_audit
fi
if [[ $1 == im-end ]]; then
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m analysis.im_end
fi
if [[ $1 == v2-report ]]; then
    shift
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m analysis.v2_report "$@"
fi
if [[ $1 == test ]]; then
    exec /fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -m unittest -v analysis.test_drift_s200
fi
if [[ ${1:-} == spectrum ]]; then
    : "${CUDA_VISIBLE_DEVICES:?GPU allocation required}"
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
    args+=(--nv)
fi
exec /fs1/software/apptainer/1.3.6/bin/apptainer exec "${args[@]}" --bind /fs1:/fs1 "$SLURM_SUBMIT_DIR/../images/verl-vllm018-dev1.sif" python -u -m analysis.drift_s200 "$@"
