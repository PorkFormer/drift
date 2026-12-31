#!/usr/bin/python3
"""CPU controller for the gsn20 S150 V2 campaign. One submission per verified transition."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
RUNS = ROOT / "runs"
SOURCE = ROOT.parent / "experiments/qwen3_4b_vanilla_dapo_8k_gsn1_s300_g256_from100/checkpoints/global_step_150"
ARMS = ("cumulative_spectral_soft", "cumulative_spectral_incremental",
        "cumulative_scalar_matched", "cumulative_diagnostic")
OLD = ("4108318", "4108339", "4108548", "4108549", "4108550")
V1 = RUNS / "4128562"
SMOKE = "4ea915eb487940ce508e05990a086fcba4392f4b7ff5069a07fe417a7051eb24"


def output(*args):
    return subprocess.check_output(args, universal_newlines=True).strip()


def campaign_plan(args):
    """Keep the extra diagnostic run out of the original four-arm report."""
    insert = args[:1] == ["--insert-mask267"]
    ids = args[1:] if insert else args
    order = ["nccl", *ARMS]
    if insert:
        if ids[:3] != ["4132931", "4132943", "4137296"]:
            raise ValueError("unexpected mask267 predecessor")
        order.insert(3, "mask267")
    if len(ids) > len(order) or len(set(ids)) != len(ids) or not all(j.isdigit() for j in ids):
        raise ValueError("invalid campaign jobs")
    return ids, order, insert


def main():
    if output("hostname", "-s") in ("th-hpc4-ln0", "th-hpc4-ln1") or not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("CPU allocation required")
    campaign = Path(os.environ["V2_DIR"])
    stage = campaign / "source"
    sys.path.insert(0, str(campaign))
    from drift_gate import verify, verify_ppo, require, read, submit, after, previous_stage, onset
    from v1_s170 import decision, KEY
    os.environ.update(DRIFT_STAGE=str(stage), DRIFT_TARGET="gsn20")
    subprocess.check_call(["sha256sum", "-c", "--quiet", str(campaign / "controller.sha256")])
    subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(stage))
    digest = hashlib.sha256((stage / "manifest.sha256").read_bytes()).hexdigest()
    require(digest == os.environ["V2_DIGEST"], "wrong V2 manifest")
    sys.path.insert(0, str(stage / "a100"))
    from v2_audit import validate_rows, ARMS as checked_arms
    require(checked_arms == ARMS, "campaign order mismatch")
    head = (stage / "DRIFT_HEAD").read_text().strip()
    require(head == os.environ["V2_COMMIT"], "wrong V2 commit")
    def state(job):
        return output("sacct", "-XnP", "-j", job, "-o", "State,ExitCode,NodeList,AllocTRES")

    receipt = read(V1 / "s170_decision.json")
    val, = [json.loads(line)["data"] for line in (V1 / "metrics.jsonl").read_text().splitlines()
            if json.loads(line)["step"] == 170]
    require(receipt["job"] == V1.name and receipt["watcher"] == "4130029"
            and receipt["score"] == val[KEY] and receipt["checkpoint_checked"]
            and receipt["action"] == decision(val), "wrong S170 decision")
    prior = [RUNS / x for x in OLD]
    for i, (phase, arm) in enumerate((("noop", "vanilla"), ("restore", "vanilla"),
                                     ("smoke", "vanilla"), ("smoke", "spectral_soft"),
                                     ("smoke", "scalar_matched"))):
        verify(prior[i], phase, arm, SMOKE, SOURCE, prior[0] if i == 1 else None, "gsn20")
    _, old = previous_stage(V1 / "source")
    vanilla = RUNS / "4112496"
    verify(vanilla, "formal", "vanilla", old, SOURCE, prior[2], "gsn20")
    require(onset(vanilla, SOURCE) is not None, "Vanilla did not reproduce")
    if receipt["action"] == "continue":
        require(state(V1.name).startswith("COMPLETED|0:0|gsn20|"), "V1 incomplete")
        verify(V1, "formal", "spectral_soft", old, SOURCE, prior[3], "gsn20")
    else:
        require(state(V1.name).startswith("CANCELLED"), "unexpected V1 exit")
    user = os.environ["USER"]
    require(any("Nodes=gsn20 " in l and "Users="+user+" " in l and "State=ACTIVE" in l
                for l in output("scontrol", "show", "res", "-o").splitlines()), "lost reservation")
    node = ["-p", "gpu5", "-w", "gsn20", "--reservation="+user]
    whole = node + ["--exclusive", "--gpus-per-node=8", "-c64", "--mem=800G"]
    cpu = ["-p", "gpu5", "-c4", "--mem=16G", "-t", "00:25:00"]
    ids, order, insert = campaign_plan(sys.argv[1:])
    stages = [(stage, digest, head)] * len(ids)
    regular = stage
    if insert:
        regular = RUNS / "v2-stop-PUM8Rltt/source"
        regular_digest = "a6ec96f226d6ef124227d0fae6a9a8392067209ddcd1c60e83b3238701be427e"
        regular_head = "ccc10719d83d05275802685ccf999dfb7790c8eb"
        subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(regular))
        require(hashlib.sha256((regular / "manifest.sha256").read_bytes()).hexdigest() == regular_digest
                and (regular / "DRIFT_HEAD").read_text().strip() == regular_head, "changed dual-stop stage")
        for i in range(2, len(ids)):
            if order[i] != "mask267":
                stages[i] = (regular, regular_digest, regular_head)
    if ids[:2] == ["4132931", "4132943"]:
        original = RUNS / "v2-XQpPecR9/source"
        old_digest = "8b1c98a64a6d35857f0a78f2f5804c383a194f2c653e0d025f51f08c5174fb7b"
        old_head = "a6b45993a3ce73bf2cfecb6081a2201a6189c831"
        subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(original))
        require(hashlib.sha256((original / "manifest.sha256").read_bytes()).hexdigest() == old_digest
                and (original / "DRIFT_HEAD").read_text().strip() == old_head, "changed V2-A stage")
        stages[:2] = [(original, old_digest, old_head)] * 2
    for i, job in enumerate(ids):
        status = state(job)
        require(status.startswith("COMPLETED|0:0|gsn20|") and "gres/gpu:tesla=8" in status, status)
        path = RUNS / job
        expected, implementation, revision = stages[i]
        require((path / "source").resolve() == expected, "wrong stage")
        logs = path.with_suffix(".out").read_text(errors="replace")
        if i == 0:
            require(all(x in logs for x in ("nccl", "V2_FSDP_WRITE_AND_IDENTITY_PASS", "V2_FRESH_RESTORE_PASS",
                                            "ROLLOUT_EXPORT_PASS", "FRESH_PROCESS_RESTORE_PASS")), "GPU tests failed")
        else:
            masked = order[i] == "mask267"
            arm = ARMS[3] if masked else order[i]
            meta = verify(path, "formal", arm, implementation, SOURCE, None, "gsn20")
            require(meta.get("mask267", False) == masked, "unexpected mask267 setting")
            require(meta["drift_commit"] == revision and "ROLLOUT_REPLICA_PASS" in logs, "missing V2 replica audit")
            verify_ppo(path, meta)
            validate_rows(path, meta)
            observations = [json.loads(l) for l in (path / "im_end.jsonl").read_text().splitlines()]
            require([o["step"] for o in observations] == list(range(151, meta["stop_step"]+1))
                    and all(o["version"] == o["step"]-1 and o["actor"]["all"]["trajectories"] == 2048
                            and o["entropy"] is not None for o in observations), "incomplete im_end data")
            if expected in (stage, regular):
                require(meta["train_stop_token_ids"] == [151643, 151645]
                        and meta["validation_stop_token_ids"] == [151643]
                        and all(o[k]["all"]["tail_tokens"] == 0 for o in observations
                                for k in ("generated", "actor")), "training stop protocol violated")
            if masked:
                require(meta["triggers"] == 0 and not meta["rule"]["enabled"]
                        and meta["stop_step"] == 200 and meta["actual_updates"] == 800
                        and all(o[k]["all"]["unmapped"] == 0 for o in observations for k in ("generated", "actor"))
                        and all("MASK267_KERNEL_PASS torch."+dt in logs for dt in ("float32", "bfloat16")),
                        "mask267 training checks failed")
                for phase in ("old", "actor"):
                    for rank in range(8):
                        row = read(path / ("mask267_%s_%d.json" % (phase, rank)))
                        require((row["phase"], row["rank"], row["width"], row["limit"]) ==
                                (phase, rank, 151936, 151669) and row["rows"] > 0, "missing policy mask")
    if ids[1:]:
        last = RUNS / ids[-1]
        # Evaluation receipts must match the corresponding training implementation.
        os.environ["DRIFT_STAGE"] = str(stages[-1][0])
        report_jobs = [job for name, job in zip(order, ids) if name in ARMS]
        postprocess(campaign, last, report_jobs, cpu, node, submit, after, read, require)
    if len(ids) == len(order):
        return
    name = order[len(ids)]
    target = stage if name == "mask267" else regular
    os.environ["DRIFT_STAGE"] = str(target)
    job_script = target / "scripts/a100_job.sh"
    quota = next(l.split() for l in output("lfs", "quota", "-u", user, "/fs1").splitlines()
                 if l.strip().startswith("/fs1 "))
    free = (int(quota[3])-int(quota[1]))/1024**2
    print("available GiB", free, "next", name, flush=True)
    if insert and len(ids) >= 4 and free <= (110 if name == ARMS[3] else 270):
        (campaign / "quota_pause.json").write_text(json.dumps(dict(next_arm=name, free_gib=free, jobs=ids)))
        print("PAUSED_FOR_QUOTA", name, free, flush=True)
        return
    require(free > (110 if name == ARMS[3] else 270), "insufficient checkpoint space")
    with (campaign / (name+".lock")).open("x") as f:
        if not ids:
            jid = submit("v2-nccl", whole+["-t", "00:20:00"], job_script, "gpu")
        elif name == "mask267":
            jid = submit("mask267-s200", whole+["-t", "7-00:00:00"], job_script, "train", "formal",
                         ARMS[3], "--mask267", "--passed", *prior[2:])
        else:
            jid = submit("v2-"+name, whole+["-t", "7-00:00:00"], job_script, "train", "formal", name,
                         "--passed", *prior[2:])
        f.write(jid+"\n")
    submit("v2-verify", cpu + after(jid), campaign / "v2_gate.py", *sys.argv[1:], jid)


def postprocess(campaign, root, jobs, cpu, node, submit, after, read, require):
    tool = campaign / "drift_analysis.sh"
    gpu = node + ["--gres=gpu:1", "-c8", "--mem=100G", "-t", "04:00:00"]
    config = read(root / "completed.json")
    eval_stage = (RUNS / "4110708/source").resolve()
    baseline = read(RUNS / "4110708/evaluation.json")
    require(hashlib.sha256((eval_stage / "manifest.sha256").read_bytes()).hexdigest()
            == baseline["implementation"], "wrong evaluation implementation")
    subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(eval_stage))
    for step in range(160, config["stop_step"]+1, 10):
        hf = root / "checkpoints" / ("global_step_%s" % step) / "actor/huggingface"
        require(not list(hf.glob("*.safetensors")), "unexpected V2 HF export")
    output_path = root / "postprocess_jobs.json"
    with output_path.open("x") as f:
        ids = dict(training=submit("v2-plots", cpu, tool, "training", root),
                   spectrum=submit("v2-windows", gpu, tool, "spectrum", root))
        if config["rule"]["kind"] != ARMS[3] or config.get("mask267"):
            for step in ("170", "200"):
                job = submit("v2-eval-"+step, gpu, Path(os.environ["DRIFT_STAGE"]) / "scripts/a100_job.sh", "eval",
                             root / "checkpoints" / ("global_step_"+step))
                ids[step] = job
                ids["scores"+step] = submit("v2-ci", cpu+after(job), tool, "evaluate", RUNS / job)
        json.dump(ids, f, indent=2)
    if len(jobs) == len(ARMS):
        results = [read(RUNS / j / "postprocess_jobs.json") for j in jobs]
        deps = [job for table in results for key, job in table.items()
                if key not in ("170", "200") and not output("sacct", "-XnP", "-j", job, "-o",
                                                            "State").startswith("COMPLETED")]
        submit("v2-report", cpu+(after(":".join(deps)) if deps else []), tool, "v2-report", *jobs)


if __name__ == "__main__":
    main()
