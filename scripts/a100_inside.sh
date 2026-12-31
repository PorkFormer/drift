#!/bin/bash
set -euo pipefail
case "$1" in
inventory) python -m a100.inventory checkpoint_inventory.csv ;;
roundtrip) python -m a100.tests.roundtrip ;;
cpu)
  python -m unittest -v a100.tests.test_filters a100.tests.test_weights a100.tests.test_ppo a100.tests.test_cumulative a100.tests.test_tails a100.tests.test_policy_support
  torchrun --standalone --nproc-per-node=3 -m a100.tests.distributed
  python -m unittest -v a100.tests.test_launch a100.tests.test_audit
  python -c "from a100.evaluate import panel, SOURCE, Path; panel(SOURCE,Path.cwd());print('PANEL_PASS')"
  ;;
gpu|fsdp-cpu)
  for phase in write reload; do
    torchrun --standalone --nproc-per-node=2 -m a100.tests.fsdp "$1" "$phase"
  done ;;
train) shift; export OMP_NUM_THREADS=2; python -m a100.train "$@" ;;
eval-smoke) shift; export OMP_NUM_THREADS=16; python -m a100.evaluate --smoke "$@" ;;
eval) shift; export VLLM_ENABLE_V1_MULTIPROCESSING=0; python -m a100.evaluate "$@" ;;
compare) shift; python -m a100.compare "$@" ;;
*) exit 64 ;;
esac
