#!/usr/bin/python3
"""One-shot S170 decision for the frozen gsn20 V1 run only."""
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

JOB = "4128562"
KEY = "val-core/math_dapo/acc/mean@1"
ROOT = Path.cwd() / "runs" / JOB


def require(ok):
    if not ok:
        raise ValueError("unverified S170 decision input")


def decision(metrics):
    score = metrics[KEY]
    require(metrics["training/global_step"] == 170 and metrics["training/rollout_policy_version"] == 169
            and type(score) in (int, float) and 0 <= score <= 1)
    return "stop" if score <= 0.20 else "continue"


def checkpoint(root):
    folder = root / "checkpoints/global_step_170"
    require(int((folder.parent / "latest_checkpointed_iteration.txt").read_text()) >= 170)
    files = [folder / "data.pt"]
    for i in range(8):
        for prefix in ("model_world_size_8", "optim_world_size_8", "extra_state_world_size_8", "filter_state"):
            files.append(folder / "actor" / ("%s_rank_%d.pt" % (prefix, i)))
    for path in files:
        with zipfile.ZipFile(str(path)) as archive:
            require(any(k.endswith("/data.pkl") for k in archive.namelist()))
    rows = [json.loads(line) for line in (root / "updates.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["ppo_outer_step"] == 170]
    require([r["global_optimizer_update"] for r in rows] == list(range(2705, 2721))
            and all(not r["optimizer_step_skipped"] and r["write_error_fro"] <= r["write_error_bound"] for r in rows))
    require("publish_complete policy_version=170 " in root.with_suffix(".out").read_text(errors="replace"))


def main():
    host = subprocess.check_output(["hostname", "-s"], universal_newlines=True).strip()
    require(host not in ("th-hpc4-ln0", "th-hpc4-ln1") and os.environ.get("SLURM_JOB_ID"))
    cfg = json.loads((ROOT / "filter_config.json").read_text())
    require(cfg["output"] == str(ROOT) and cfg["rule"]["kind"] == "spectral_soft"
            and cfg["implementation"] == "7b51787eca8340ee4c5f9f3f08d73c4031ca19fef0035424cbf89d336d78c065")
    while True:
        status = subprocess.check_output(["squeue", "-h", "-j", JOB, "-o", "%T %N %u"], universal_newlines=True)
        require(status.strip() == "RUNNING gsn20 " + os.environ["USER"])
        lines = (ROOT / "metrics.jsonl").read_text().splitlines(True)
        rows = [json.loads(line) for line in lines if line.endswith("\n")]
        if rows[-1]["step"] >= 170:
            break
        time.sleep(60)
    metrics, = [r["data"] for r in rows if r["step"] == 170]
    action = decision(metrics)
    checkpoint(ROOT)
    receipt = dict(job=JOB, action=action, step=170, metric=KEY, score=metrics[KEY],
                   threshold=0.20, checkpoint_checked=True, watcher=os.environ["SLURM_JOB_ID"])
    print(receipt, flush=True)
    with (ROOT / "s170_decision.json").open("x") as f:
        json.dump(receipt, f, indent=2)
    if action == "stop":
        subprocess.check_call(["scancel", JOB])


if __name__ == "__main__":
    main()
