#!/usr/bin/python3
"""Validate the independent S150 mask267 run and queue analyses without declaring V2-B complete."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

campaign = Path(os.environ["V2_DIR"])
stage = campaign / "source"
job = sys.argv[1]
if (not os.getenv("SLURM_JOB_ID") or not job.isdigit() or
        (campaign / "mask267.lock").read_text().strip() != job):
    raise RuntimeError("expected independent scheduled run")
subprocess.check_call(["sha256sum","-c","--quiet",str(campaign/"controller.sha256")])
subprocess.check_call(["sha256sum","-c","--quiet","manifest.sha256"],cwd=str(stage))
sys.path[:0] = [str(campaign),str(stage/"a100")]
from v2_gate import SOURCE, RUNS, postprocess, output
from drift_gate import verify, verify_ppo, require, read, submit, after
from v2_audit import validate_rows

path = RUNS/job
digest = hashlib.sha256((stage/"manifest.sha256").read_bytes()).hexdigest()
require((path/"source").resolve()==stage and digest==os.environ["V2_DIGEST"], "stage mismatch")
state=output("sacct","-XnP","-j",job,"-o","State,ExitCode,NodeList,AllocTRES")
require(state.startswith("COMPLETED|0:0|gsn20|") and "gres/gpu:tesla=8" in state,state)
meta=verify(path,"formal","cumulative_diagnostic",digest,SOURCE,None,"gsn20")
verify_ppo(path,meta)
require(meta["mask267"] and not meta["rule"]["enabled"] and meta["triggers"]==0
        and meta["drift_commit"]==os.environ["V2_COMMIT"] and validate_rows(path,meta)==800
        and meta["train_stop_token_ids"]==[151643,151645] and meta["validation_stop_token_ids"]==[151643],
        "wrong training protocol")
logs=path.with_suffix(".out").read_text(errors="replace")
require("ROLLOUT_REPLICA_PASS" in logs and all("MASK267_KERNEL_PASS torch."+dt in logs
        for dt in ("float32","bfloat16")), "missing GPU checks")
for phase in ("old","actor"):
    for rank in range(8):
        r=read(path/("mask267_%s_%d.json"%(phase,rank)))
        require((r["rank"],r["phase"],r["limit"],r["width"])==(rank,phase,151669,151936) and r["rows"]>0,"mask receipt")
rows=[json.loads(line) for line in (path/"im_end.jsonl").read_text().splitlines()]
require([r["step"] for r in rows]==list(range(151,201)) and
        all(r["version"]==r["step"]-1 and r["actor"]["all"]["trajectories"]==2048
            and r["entropy"] is not None and all(r[k]["all"]["tail_tokens"]==r[k]["all"]["unmapped"]==0
            for k in ("generated","actor")) for r in rows),"sampling violations")
os.environ["DRIFT_STAGE"]=str(stage)
cpu=["-p","gpu5","-c4","--mem=16G","-t","00:25:00"]
node=["-p","gpu5","-w","gsn20","--reservation="+os.environ["USER"]]
postprocess(campaign,path,[job],cpu,node,submit,after,read,require)
print("MASK267_S200_VERIFIED",job)
