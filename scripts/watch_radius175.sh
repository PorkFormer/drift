#!/bin/bash
# Scheduler and log management only. All verification runs inside the allocation.
set -euo pipefail
hostname -s
cd "$(dirname "$0")/.."
r=$PWD/runs/4168621
p=$(cat "$r/s175_pack")
exec 9>"$r/s175.lock"
flock -n 9
[[ $p == "$PWD"/runs/early175-* && -f "$p/EARLY175" && -f "$p/DIRECTION" ]]
state() { squeue -h -j "$1" -o %T; }
safe() {
  [[ ! -e "$r/STOP_EXPERIMENT" && ! -e "$p/STOP_EXPERIMENT" &&
     ! -e runs/direction10-z80rl2vp/STOP_EXPERIMENT && ! -e runs/radius-jQKVxs9R/STOP_EXPERIMENT &&
     ! -e runs/4164797/STOP_EXPERIMENT && ! -e "$r/failure.jsonl" && ! -e "$r/completed.json" ]]
}
chain() {
  [[ $(state 4168621) == RUNNING ]]
  for pair in 4168622:4168621 4174342:4168622 4174343:4174342; do
    [[ $(squeue -h -j "${pair%:*}" -o '%T %E') == "PENDING afterok:${pair#*:}(unfulfilled)" ]]
  done
}
trap 'echo "$(date -Is) EXIT $?"' EXIT
safe
chain
[[ ! -e "$r/s175_switch.json" && ! -e "$r/s175_continue.json" ]]
echo "$(date -Is) ARMED $p"
while :; do
  safe
  if ! status=$(state 4168621); then sleep 30; continue; fi
  [[ $status == RUNNING ]]
  latest=$(cat "$r/checkpoints/latest_checkpointed_iteration.txt")
  step=$(tail -1 "$r/stability.csv"|cut -d, -f1)
  echo "$(date -Is) PPO=$step checkpoint=$latest"
  [[ $step -le 175 && $latest -le 175 ]]
  if [[ $step == 175 && $latest == 175 ]]; then break; fi
  sleep 30
done
hostname -s
TEST_PATH="$p/verl:$p:$p/analysis:$PWD" yhrun --jobid=4168621 --overlap --exact -N1 -n1 -c2 --gres=none nice -n 15 bash "$p/a100/radius/check.sh" python -u -m a100.radius.s175
if [[ -s "$r/s175_continue.json" ]]; then echo KEEP_ORIGINAL_CHAIN; exit 0; fi
[[ -s "$r/s175_verified.json" && $(tail -1 "$r/stability.csv"|cut -d, -f1) == 175 ]]
safe
chain
scontrol show reservation zhushoufei | grep -q 'Nodes=gsn20 '
scontrol show reservation zhushoufei | grep -q 'Users=zhushoufei '
[[ $(grep -c 'NVIDIA A800-SXM4-80GB, 81920' "$r/hardware.csv") == 8 ]]
lfs quota -u "$USER" /fs1 | awk '$1=="/fs1" && $4-$2>290*1024*1024 {ok=1} END {exit !ok}'
opts=(-p gpu5 --reservation=zhushoufei -w gsn20 -N1 --exclusive --gpus-per-node=8 --cpus-per-gpu=8 --mem=0 --no-requeue --kill-on-invalid-dep=yes -o "$PWD/runs/%j.out")
hostname -s
train=$(yhbatch --parsable "${opts[@]}" --dependency=afterany:4168621 -t 2-00:00:00 -J direction10 "$p/scripts/radius_job.sh" "$p" train)
train=${train%%;*}
[[ $train =~ ^[0-9]+$ ]]
echo "new train $train"
trap 'scancel -t PENDING "$train" ${evaluation:-} || true' ERR
evaluation=$(yhbatch --parsable "${opts[@]}" --dependency="afterok:$train" -t 08:00:00 -J direction10-eval "$p/scripts/radius_job.sh" "$p" eval "$train")
evaluation=${evaluation%%;*}
[[ $evaluation =~ ^[0-9]+$ ]]
echo "new evaluation $evaluation"
[[ $(squeue -h -j "$train" -o '%T %E') == "PENDING afterany:4168621(unfulfilled)" ]]
[[ $(squeue -h -j "$evaluation" -o '%T %E') == "PENDING afterok:$train(unfulfilled)" ]]
safe
chain
[[ $(cat "$r/checkpoints/latest_checkpointed_iteration.txt") == 175 && $(tail -1 "$r/stability.csv"|cut -d, -f1) == 175 ]]
trap - ERR
scancel -t PENDING 4174343 4174342 4168622
for id in 4174343 4174342 4168622; do [[ -z $(state "$id") ]]; done
safe
printf '{"radius":"4168621","train":"%s","eval":"%s","pack":"%s","time":"%s"}\n' "$train" "$evaluation" "$p" "$(date -Is)" >"$r/s175_switch.tmp"
mv "$r/s175_switch.tmp" "$r/s175_switch.json"
scancel -t RUNNING 4168621
echo "EARLY_STOP $train $evaluation"
squeue -j "4168621,$train,$evaluation" -o '%i %T %E %R'
