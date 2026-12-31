#!/bin/bash
set -euo pipefail
node=$(hostname -s)
[[ $node == gsn20 && $SLURM_JOB_PARTITION == gpu5 && -c /dev/fuse ]]
cd "$SLURM_SUBMIT_DIR"
root=$PWD
stage=$(realpath "$1")
step=$2
case $step in
  170) vanilla=4117563 ;;
  200) vanilla=4117566 ;;
  *) exit 64 ;;
esac
job=$root/runs/$SLURM_JOB_ID
mkdir "$job"
ln -s "$stage" "$job/source"
(cd "$stage"; sha256sum -c --quiet manifest.sha256)
export PATH="$HOME/rlvr/verify_20260916/sqf/bin:$HOME/agentic_rl_verl/toolchains/bin:$PATH"
export APPTAINERENV_PYTHONPATH="$stage:$stage/analysis:$root/runs/4154481/source/verl:$root"
export APPTAINERENV_DRIFT_ROOT=$root APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_HF_DATASETS_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4 APPTAINERENV_PYTHONUNBUFFERED=1 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_VLLM_ENABLE_V1_MULTIPROCESSING=0
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES APPTAINERENV_HIP_VISIBLE_DEVICES APPTAINERENV_ROCR_VISIBLE_DEVICES SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_ROCR_VISIBLE_DEVICES
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?}"
export TMPDIR=$(mktemp -d "/tmp/drift-$SLURM_JOB_ID-XXXXXXXX")
cache=$(mktemp -d "/dev/shm/drift-$SLURM_JOB_ID-XXXXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export APPTAINERENV_TRITON_CACHE_DIR="$cache/triton" APPTAINERENV_VLLM_CACHE_ROOT="$cache/vllm" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
cd "$job"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > hardware.csv
cmd=(/fs1/software/apptainer/1.3.6/bin/apptainer exec --bind /fs1:/fs1 --nv "$HOME/rlvr/images/verl-vllm018-dev1.sif" python)
"${cmd[@]}" -m a100.evaluate "$root/runs/4154481/checkpoints/global_step_$step" --force-merge
"${cmd[@]}" - "$root/runs/$vanilla" "$root/runs/4110708" <<'PY'
from a100.compare import compare,sha,Path,json
import sys
for label,base in zip(('Vanilla','S150'),sys.argv[1:],strict=True):
    result=compare(Path(base),Path.cwd(),v2_stage=sha(Path('source/manifest.sha256')))
    Path(f'paired_vs_{label}.json').write_text(json.dumps(result,indent=2))
    print(label,result,flush=True)
PY
