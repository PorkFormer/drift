#!/bin/bash
# One campaign only. A failed or absent S170 decision must never launch training.
set -euo pipefail
hostname -s
cd "$(dirname "$0")/.."
[[ -z $(git status --porcelain -- a100 scripts analysis) ]]
[[ ! -e runs/formal-4108318-scalar_matched.lock ]]
[[ $(sacct -XnP -j 4129958 -o State) == CANCELLED* ]]
[[ $(sacct -XnP -j 4130029 -o State) == RUNNING ]]
[[ $(squeue -h -j 4128562 -o '%T %N') == "RUNNING gsn20" ]]
for j in 4130126 4130573 4130110 4130580 4130140 4130299; do
    [[ $(sacct -XnP -j "$j" -o State,ExitCode) == 'COMPLETED|0:0' ]]
done
grep -q V2_FRESH_RESTORE_PASS runs/4130126.out
grep -q GLOO_ORACLE_PASS runs/4130573.out
grep -q V1_PROOF_AND_STOP_GATE_PASS runs/4130140.out
grep -q FP32_ROUNDTRIP_PASS runs/4130110.out
grep -q '^OK$' runs/4130580.out
[[ $(squeue -h -j 4130349 -o '%T %r') == 'PENDING Dependency' ]]
[[ $(cat "$(cat runs/v2-4128562-im-end.lock)/gate.id") == 4130349 ]]
dir=$(mktemp -d "$PWD/runs/v2-XXXXXXXX")
export V2_DIR="$dir"
bash scripts/a100_prepare.sh "$dir/source"
export V2_COMMIT="$(cat "$dir/source/DRIFT_HEAD")"
export V2_DIGEST="$(sha256sum "$dir/source/manifest.sha256" | cut -d' ' -f1)"
cp scripts/{v2_gate.py,v1_s170.py,drift_gate.py,drift_analysis.sh} "$dir/"
cp scripts/drift_gate.py "$dir/source/scripts/"
touch "$dir/source/scripts/__init__.py"
sha256sum "$dir"/*.py "$dir"/drift_analysis.sh "$dir"/source/analysis/{drift_s200,v2_report,im_end}.py \
    "$dir"/source/scripts/{__init__,drift_gate}.py > "$dir/controller.sha256"
printf '%s\n' "$dir" "$V2_COMMIT" "$V2_DIGEST" | tee "$dir/version"
( set -C; echo "$dir" > runs/v2-4128562-unmapped.lock )
[[ $(squeue -h -j 4130349 -o '%T %r') == 'PENDING Dependency' ]]
scontrol hold 4130349
[[ $(squeue -h -j 4130349 -o '%T %r') == 'PENDING JobHeldUser' ]]
yhbatch --parsable -N1 -n1 -p gpu5 -c4 --mem=16G -t 00:25:00 -J v2-verify \
    --dependency=afterok:4130029,afterany:4128562 --kill-on-invalid-dep=yes \
    -o "$PWD/runs/%j.out" "$dir/v2_gate.py" | tee "$dir/gate.id"
scontrol show job "$(cat "$dir/gate.id")" > "$dir/queue.txt"
grep -E 'Command=|JobState=|JobId=' "$dir/queue.txt"
grep -Fq 'Dependency=afterok:4130029(unfulfilled),afterany:4128562(unfulfilled)' "$dir/queue.txt"
grep -Fq "Command=$dir/v2_gate.py" "$dir/queue.txt"
[[ $(squeue -h -j 4130349 -o '%T %r') == 'PENDING JobHeldUser' ]]
scancel 4130349
