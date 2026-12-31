#!/bin/bash
set -euo pipefail
hostname -s > /dev/null
cd "$(dirname "$0")/.."
mkdir -p runs
case "${CPU_PARTITION:-debug}" in
    debug) cpu=(-p debug -x cn1772) ;;
    gpu5) cpu=(-p gpu5) ;; # CPU-only allocation, no GPU request
    *) echo "Expected CPU_PARTITION=debug or gpu5" >&2; exit 64 ;;
esac
case "${1:-}" in
    roundtrip) allocation=("${cpu[@]}" -c8 --mem=96G -t 00:30:00) ;;
    inventory|cpu|fsdp-cpu|compare) allocation=("${cpu[@]}" -c4 --mem=24G -t 00:20:00) ;;
    gpu) allocation=(-p gpu5,gpu1 --gres=gpu:2 -c 16 -t 00:15:00) ;;
    train)
        case "${DRIFT_TARGET:-default}" in
            default) allocation=(-p gpu1 --exclusive) ;;
            gsn20) allocation=(-p gpu5 -w gsn20 --reservation="$USER" --exclusive) ;;
            *) echo 'Expected DRIFT_TARGET=default or gsn20' >&2; exit 64 ;;
        esac
        allocation+=(--gres=gpu:8 --cpus-per-task=64 --mem=800G -t 7-00:00:00)
        ;;
    eval-smoke) allocation=("${cpu[@]}" -c16 --mem=100G -t 00:30:00) ;;
    eval) allocation=(-p gpu1,gpu5 --gpus-per-node=1 --cpus-per-gpu=8 --mem=96G -t 04:00:00) ;;
    *) echo "Expected inventory|roundtrip|cpu|gpu|fsdp-cpu|train|eval|eval-smoke|compare" >&2; exit 64 ;;
esac
if [[ $1 != inventory ]]; then
    stage=$(mktemp -d "$PWD/runs/stage-XXXXXXXX")
    export DRIFT_STAGE="$stage/source"
    bash scripts/a100_prepare.sh "$DRIFT_STAGE"
fi
if [[ $1 == gpu ]]; then
    exec yhrun --immediate=60 -N1 -n1 "${allocation[@]}" --output="$PWD/runs/%j.out" bash scripts/a100_job.sh "$@"
fi
exec yhbatch --parsable -N1 -n1 "${allocation[@]}" -o "$PWD/runs/%j.out" scripts/a100_job.sh "$@"
