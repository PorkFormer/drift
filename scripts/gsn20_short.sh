#!/bin/bash
# Use the caller's active reservation for one short stage only.
set -euo pipefail
hostname -s >&2
cd "$(dirname "$0")/.."
case "${1:-}" in
  noop|restore|smoke) ;;
  *) echo 'Expected noop|restore|smoke followed by arm and stage options' >&2; exit 64 ;;
esac
mkdir -p runs
export DRIFT_STAGE="$(mktemp -d "$PWD/runs/stage-XXXXXXXX")/source"
bash scripts/a100_prepare.sh "$DRIFT_STAGE"
yhbatch --parsable -J "eh-$1-$2" -p gpu5 --reservation="$USER" -w gsn20 \
    -N1 -n1 --gres=gpu:8 -c64 --mem=800G -t 05:00:00 -o "$PWD/runs/%j.out" \
    scripts/a100_job.sh train "$@"
