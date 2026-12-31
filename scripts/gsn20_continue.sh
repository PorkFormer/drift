#!/bin/bash
# Continue verified smoke runs through the CPU gate. Never submit a training job directly.
set -euo pipefail
hostname -s
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo "usage: $0 runs/gsn20-XXXXXXXX | --archived" >&2; exit 64; }
dep=()
if [[ $1 == --archived ]]; then
    ids=(4108318 4108339 4108548 4108549 4108550)
    [[ ! -e runs/formal-4108318-vanilla.lock ]]
    campaign=$(dirname "$(realpath runs/4108548/source)")
else
    campaign=$(realpath "$1")
    mapfile -t ids < <(awk '{print $1}' "$campaign/jobs.txt")
    [[ ${#ids[@]} == 6 && ${ids[5]} =~ ^[0-9]+$ ]]
    [[ $(squeue -h -j "${ids[5]}" -o '%T %r') == 'PENDING JobHeldUser' ]]
    dep=(--dependency="afterok:${ids[4]}")
fi
[[ ! -e "$campaign/continuation.txt" ]]
export DRIFT_TARGET=gsn20 DRIFT_S150_EVAL=4110708
export DRIFT_EVAL_STAGE="$(readlink -f "runs/$DRIFT_S150_EVAL/source")"
export DRIFT_SMOKE_STAGE="$campaign/source"
export DRIFT_SMOKE_DIGEST=$(sha256sum "$DRIFT_SMOKE_STAGE/manifest.sha256" | cut -d' ' -f1)
for stage in "$DRIFT_SMOKE_STAGE" "$DRIFT_EVAL_STAGE"; do
    (cd "$stage"; sha256sum -c --quiet manifest.sha256)
done
dir=$(mktemp -d "$PWD/runs/continue-XXXXXXXX")
export DRIFT_STAGE="$dir/source" DRIFT_GATE="$dir/drift_gate.py"
bash scripts/a100_prepare.sh "$DRIFT_STAGE"
export DRIFT_COMMIT=$(cat "$DRIFT_STAGE/DRIFT_HEAD")
export DRIFT_FORMAL_DIGEST=$(sha256sum "$DRIFT_STAGE/manifest.sha256" | cut -d' ' -f1)
if [[ $1 == --archived ]]; then
    [[ $DRIFT_SMOKE_DIGEST == 4ea915eb487940ce508e05990a086fcba4392f4b7ff5069a07fe417a7051eb24 ]]
    [[ $(grep -vE '  (a100/train.py|scripts/a100_submit.sh)$' "$DRIFT_STAGE/manifest.sha256" | sha256sum | cut -d' ' -f1) == 3af205f7e9cf41711f4c213c065116f7d0e0d1979fcb59d29521208b9bb5e29f ]]
else
    diff -u <(grep -vE '  (a100/train.py|scripts/a100_submit.sh)$' "$DRIFT_SMOKE_STAGE/manifest.sha256") \
        <(grep -vE '  (a100/train.py|scripts/a100_submit.sh)$' "$DRIFT_STAGE/manifest.sha256")
fi
cp scripts/{drift_gate.py,drift_analysis.sh} "$dir"
sha256sum analysis/drift_s200.py scripts/drift_analysis.sh scripts/drift_gate.py > "$dir/analysis.sha256"
printf '%s\n' "$dir" "$DRIFT_COMMIT" "$DRIFT_SMOKE_DIGEST" "$DRIFT_FORMAL_DIGEST"
jid=$(yhbatch --parsable -p gpu5 --reservation="$USER" -w gsn20 -N1 -n1 -c2 --mem=8G \
    -t 00:15:00 -J drift156-verify -o "$PWD/runs/%j.out" --kill-on-invalid-dep=yes \
    "${dep[@]}" "$DRIFT_GATE" "${ids[@]:0:5}")
printf '%s %s\n' "$jid" "$dir" | tee "$campaign/continuation.txt"
scontrol show job "$jid"
