#!/bin/bash
# Launch the five linked validation jobs and the CPU verifier, no direct formal job.
set -euo pipefail
hostname -s
cd "$(dirname "$0")/.."
export DRIFT_TARGET=gsn20 DRIFT_S150_EVAL=4110708
export DRIFT_EVAL_STAGE="$(readlink -f "runs/$DRIFT_S150_EVAL/source")"
test -s "runs/$DRIFT_S150_EVAL/evaluation.json"
(cd "$DRIFT_EVAL_STAGE"; sha256sum -c --quiet manifest.sha256)
dir=$(mktemp -d "$PWD/runs/gsn20-XXXXXXXX")
export DRIFT_STAGE="$dir/source" DRIFT_GATE="$dir/drift_gate.py"
bash scripts/a100_prepare.sh "$DRIFT_STAGE"
export DRIFT_COMMIT="$(cat "$DRIFT_STAGE/DRIFT_HEAD")"
cp scripts/{drift_gate.py,drift_analysis.sh} "$dir"
sha256sum analysis/drift_s200.py scripts/drift_analysis.sh scripts/drift_gate.py > "$dir/analysis.sha256"
echo "$dir"
common=(--parsable -p gpu5 --reservation="$USER" -w gsn20 -N1 -n1 -o "$PWD/runs/%j.out" --kill-on-invalid-dep=yes)
jobs=()
dep=()
submit_short_stage(){
    local id
    id=$(yhbatch "${common[@]}" "${dep[@]}" --gres=gpu:8 -c64 --mem=800G -t 05:00:00 -J "eh-$1-$2" "$DRIFT_STAGE/scripts/a100_job.sh" train "$@")
    jobs+=("$id")
    dep=("--dependency=afterok:$id")
    echo "$id $*" | tee -a "$dir/jobs.txt"
}
submit_short_stage noop vanilla
noop="$PWD/runs/${jobs[0]}"
submit_short_stage restore vanilla --resume "$noop/checkpoints/global_step_152" --passed "$noop"
for arm in vanilla spectral_soft scalar_matched; do
    submit_short_stage smoke "$arm" --passed "$PWD/runs/${jobs[1]}"
done
yhbatch "${common[@]}" "${dep[@]}" -c2 --mem=8G -t 00:15:00 -J drift-verify "$DRIFT_GATE" "${jobs[@]}" | tee -a "$dir/jobs.txt"
