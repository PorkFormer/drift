#!/usr/bin/python3
"""Run on a scheduled CPU node after successful training. Submit at most one next arm."""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def verify(root, phase, arm, implementation, source, prior=None, target="default"):
    c = read(root / "completed.json")
    start = 152 if phase == "restore" else (156 if phase == "formal" and prior else 150)
    if start == 156:
        require(segments(root, source) == [prior, root], "wrong S156 branch")
    stop = dict(noop=152, restore=153, smoke=156, formal=200)[phase]
    if arm == "cumulative_diagnostic" and phase == "formal" and not c.get("mask267"):
        stop = 170
    n = 16 * (stop - start)
    require(c["phase"] == phase and c["rule"]["kind"] == arm and c["output"] == str(root), "wrong stage")
    require(
        c["implementation"] == implementation
        and c["actual_updates"] == n
        and c["stop_step"] == stop
        and c["resume_step"] == start,
        "wrong implementation or budget",
    )
    require(
        c["resume_source"] == str(prior / ("checkpoints/global_step_%d" % start) if prior else source),
        "wrong lineage",
    )
    archived = implementation == "4ea915eb487940ce508e05990a086fcba4392f4b7ff5069a07fe417a7051eb24" and target == "gsn20"
    if archived:
        evidence = root.parents[1] / "a100/evidence/gsn20" / root.name
        for name in ("completed.json", "restore_ranks.json", "restore_data.json", "update_metrics.csv"):
            require((root / name).read_bytes() == (evidence / name).read_bytes(), "changed legacy evidence")
        state = subprocess.check_output(
            ["sacct", "-XnP", "-j", root.name, "-o", "State,NodeList,ExitCode,AllocTRES"],
            universal_newlines=True,
        ).strip()
        require(state.startswith("COMPLETED|gsn20|0:0|") and "gres/gpu:tesla=8" in state
                and c["hardware"] == ["NVIDIA A800-SXM4-80GB"] * 8
                and phase in ("noop", "restore", "smoke") and c["triggers"] == 0,
                "invalid archived gsn20 receipt")
    elif target == "gsn20":
        require(
            c.get("target") == target
            and c["environment"]["node"] == "gsn20"
            and c["hardware"] == ["NVIDIA A800-SXM4-80GB"] * 8,
            "gsn20 A800 proof required",
        )
    else:
        require(
            target == "default"
            and len(c["hardware"]) == 8
            and all("A100" in gpu for gpu in c["hardware"]),
            "A100 proof required",
        )
    require(
        archived or (c["environment"]["driver"] and c["environment"]["cuda"] and c["environment"]["verl"]),
        "missing runtime",
    )
    rule = c["rule"]
    require(
        (rule["enabled"], rule["tau"], rule["alpha"], rule["sigma_floor"])
        == (phase in ("formal", "smoke") and not (arm == "cumulative_diagnostic" and c.get("mask267")),
            0.8, 0.5, 0),
        "invalid rule",
    )
    ranks = read(root / "restore_ranks.json")
    require(
        len(ranks) == 8
        and all(
            r["updates"] == 16 * start
            and r["epoch"] == start
            and r["moments"]
            and r["states"] == 37
            and r["fp32_master"]
            and r["tied"]
            and set(r["rng"]) == {"random", "numpy", "cpu", "cuda"}
            for r in ranks
        ),
        "bad restore",
    )
    require(sum(r["elements"] for r in ranks) == 151936 * 2560, "incomplete E/H")
    cursor = read(root / "restore_data.json")
    require(
        cursor["actual_samples"] - cursor["saved_samples"] == 256
        and (prior or cursor["saved_samples"] == 109056),
        "cursor mismatch",
    )
    rows = list(csv.DictReader((root / "update_metrics.csv").open()))
    require(len(rows) == n and not (root / "failure.jsonl").exists(), "missing updates")
    for k, r in enumerate(rows, start * 16):
        require(
            int(r["optimizer_update_before"]) == k
            and int(r["optimizer_update_after"]) == k + 1
            and int(r["global_optimizer_update"]) == k + 1
            and int(r["ppo_outer_step"]) == k // 16 + 1
            and r["optimizer_step_skipped"] == "False"
            and float(r["write_error_fro"]) <= float(r["write_error_bound"]),
            "invalid update",
        )
        if archived:
            require(r["filter_triggered"] == "False" and float(r["write_error_fro"]) == 0
                    and float(r["norm_fro_actual"]) == float(r["norm_fro_proposed"]),
                    "archived update changed")
            if phase == "smoke":
                require(r["spectral_estimation_valid"] == "True" and 0 <= float(r["rho_proposed"]) < 0.8
                        and float(r["spectral_estimation_residual"]) <= 1e-4, "invalid legacy spectrum")
        elif r["filter_triggered"] == "False":
            require(float(r["norm_actual_minus_proposed"]) == 0, "unexpected intervention")
    logs = root.with_suffix(".out").read_text(errors="replace")
    versions = set(map(int, re.findall(r"publish_complete policy_version=(\d+)", logs)))
    require(
        set(range(start, stop + 1)).issubset(versions)
        and (phase == "formal" or "ROLLOUT_REPLICA_PASS" in logs),
        "rollout verification failed",
    )
    for s in range(160, stop + 1, 10) if phase == "formal" else [stop]:
        folder = root / ("checkpoints/global_step_%d" % s)
        require((folder / "data.pt").stat().st_size > 0, "sampler missing")
        for name in (
            "model_world_size_8",
            "optim_world_size_8",
            "extra_state_world_size_8",
            "filter_state",
        ):
            require(
                all((folder / "actor" / ("%s_rank_%d.pt" % (name, i))).stat().st_size for i in range(8)),
                "empty shard",
            )
    print("verified", root, phase, arm, n, flush=True)
    return c


def segments(root, source):
    c = read(root / "completed.json")
    if c["phase"] != "formal" or c["resume_step"] != 156:
        return [root]
    snapshot = Path(c["resume_source"])
    parent = snapshot.parents[1]
    proof = read(parent / "completed.json")
    require(
        snapshot == parent / "checkpoints/global_step_156"
        and proof["phase"] == "smoke" and proof["initial"] and not c["initial"]
        and proof["resume_source"] == str(source) and proof["resume_step"] == 150
        and proof["stop_step"] == 156 and proof["actual_updates"] == 96
        and proof["implementation"] == c["smoke_implementation"]
        and proof["rule"] == c["rule"] and proof["hardware"] == c["hardware"]
        and c["stop_step"] == 200 and c["actual_updates"] == 704
        and c["resume_updates"] == 2496,
        "invalid S156 continuation",
    )
    return [parent, root]


def metrics(parts):
    rows = []
    for i, path in enumerate(parts):
        batch = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
        if i:
            # Re-validation immediately after reload is not another PPO step.
            require(batch[0]["step"] == 156 and "actor/entropy" not in batch[0]["data"],
                    "invalid reload validation")
            batch = batch[1:]
        rows.extend(batch)
    if len(parts) == 2:
        require([r["step"] for r in rows] == list(range(150, 201)), "invalid joined steps")
    return rows


def onset(root, source=None):
    parts = segments(root, source) if source else [root]
    by_step = {m["step"]: m["data"] for m in metrics(parts)}
    values = [by_step[s]["response_length/clip_ratio"] for s in range(151, 201)]
    return next((151 + i for i in range(46) if min(values[i : i + 5]) >= 0.10), None)


def submit(name, resources, script, *args):
    cmd = (
        ["yhbatch", "--parsable", "-N1", "-n1", "-J", name, "-o", str(Path.cwd() / "runs/%j.out")]
        + resources
        + [str(script)]
        + list(map(str, args))
    )
    job = subprocess.check_output(cmd, universal_newlines=True).strip()
    print("submitted", job, cmd, flush=True)
    return job


def after(jid):
    return ["--dependency=afterok:" + jid, "--kill-on-invalid-dep=yes"]


def analyze(root, stage, runs):
    """Run one post-training analysis and two evaluations per completed arm."""
    source = runs[-1]
    receipt = Path(os.environ["DRIFT_GATE"]).with_name("analysis.sha256")
    subprocess.check_call(["sha256sum", "--check", "--quiet", str(receipt)])
    arm = read(source / "completed.json")["rule"]["kind"]
    tool = Path(os.environ["DRIFT_GATE"]).with_name("drift_analysis.sh")
    cpu = ["-p", "gpu5", "-c8", "--mem=24G", "-t", "00:30:00"]
    gpu = ["-p", "gpu5", "-w", "gsn20", "--gres=gpu:1", "-c8", "--mem=100G", "-t", "04:00:00"]
    res = subprocess.check_output(["scontrol", "show", "res", "-o"], universal_newlines=True)
    if any(
        "Nodes=gsn20 " in line and "State=ACTIVE" in line and "Users=" + os.environ["USER"] + " " in line
        for line in res.splitlines()
    ):
        gpu.append("--reservation=" + os.environ["USER"])
    eval_stage = Path(os.environ.get("DRIFT_EVAL_STAGE", str(stage)))
    baseline = read(root / "runs" / os.environ["DRIFT_S150_EVAL"] / "evaluation.json")
    require(
        hashlib.sha256((eval_stage / "manifest.sha256").read_bytes()).hexdigest()
        == baseline["implementation"],
        "frozen S150 evaluation mismatch",
    )
    subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(eval_stage))
    jobs = {}
    output = source / "postprocess_jobs.json"
    require(not output.exists(), "analysis already submitted")
    jobs["training"] = submit("drift-plots", cpu, tool, "training", source)
    jobs["spectrum"] = submit("drift-gram", gpu, tool, "spectrum", source)
    for step in ("170", "200"):
        folder = source / "checkpoints" / ("global_step_" + step)
        os.environ["DRIFT_STAGE"] = str(eval_stage)
        try:
            jid = submit(
                "eval-" + arm + "-" + step, gpu, eval_stage / "scripts/a100_job.sh", "eval", folder
            )
        finally:
            os.environ["DRIFT_STAGE"] = str(stage)
        jobs[step] = jid
        jobs["scores" + step] = submit(
            "drift-ci", cpu + after(jid), tool, "evaluate", root / "runs" / jid
        )
        baseline = [os.environ["DRIFT_S150_EVAL"]]
        for prior in runs[5:-1]:
            baseline.append(read(prior / "postprocess_jobs.json")[step])
        for base in baseline:
            dep = jid
            if not (root / "runs" / base / "evaluation.json").exists():
                dep += ":" + base
            jobs["vs_" + base + "_" + step] = submit(
                "drift-pair",
                cpu + after(dep),
                stage / "scripts/a100_job.sh",
                "compare",
                root / "runs" / base,
                root / "runs" / jid,
            )
    if len(runs) == 8:
        ids = [jobs["training"], jobs["spectrum"]]
        for prev in runs[5:-1]:
            data = read(prev / "postprocess_jobs.json")
            for key, filename in (("training", "training.csv"), ("spectrum", "windows.csv")):
                tag = "formal_" + read(prev / "completed.json")["rule"]["kind"] + "_" + prev.name
                if not (root / "a100/results_s150_s200" / tag / filename).exists():
                    ids.append(data[key])
        jobs["overview"] = submit(
            "drift-overview", cpu + after(":".join(ids)), tool, "overview", *runs[5:]
        )
    output.write_text(json.dumps(jobs, indent=2))


def previous_stage(path):
    """Only Vanilla and Spectral Soft used this pre-observer continuation."""
    stage = Path(path)
    digest = hashlib.sha256((stage / "manifest.sha256").read_bytes()).hexdigest()
    require(digest == "7b51787eca8340ee4c5f9f3f08d73c4031ca19fef0035424cbf89d336d78c065"
            and (stage / "DRIFT_HEAD").read_text().strip() == "109b76bfd599ad1a3a905c922fdb0a4f80b4d2d8",
            "unexpected earlier formal stage")
    subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(stage))
    return stage, digest


def verify_ppo(root, meta):
    rows = list(map(json.loads, (root / "ppo_spectrum.jsonl").read_text().splitlines()))
    require(meta.get("ppo_spectrum") and meta["ppo_spectrum_steps"] == len(rows)
            == meta["stop_step"] - meta["resume_step"], "incomplete PPO spectrum")
    for t, row in enumerate(rows, meta["resume_step"] + 1):
        require((row["ppo_outer_step"], row["rollout_version"], row["updates"],
                 row["first_update"], row["last_update"]) == (t, t-1, 16, 16*t-15, 16*t),
                "invalid PPO displacement boundaries")


def main():
    host = subprocess.check_output(["hostname", "-s"], universal_newlines=True).strip()
    require(
        host not in ("th-hpc4-ln0", "th-hpc4-ln1") and os.environ.get("SLURM_JOB_ID"),
        "CPU allocation required",
    )
    root = Path.cwd()
    target = os.environ.get("DRIFT_TARGET", "default")
    stage = Path(os.environ["DRIFT_STAGE"])
    require(
        (stage / "DRIFT_HEAD").read_text().strip() == os.environ["DRIFT_COMMIT"], "stage commit changed"
    )
    manifest = stage / "manifest.sha256"
    subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(stage))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    source = (
        root.parent
        / "experiments/qwen3_4b_vanilla_dapo_8k_gsn1_s300_g256_from100/checkpoints/global_step_150"
    )
    runs = [root / "runs" / job for job in sys.argv[1:]]
    require(5 <= len(runs) <= 8, "missing proof")
    arms = ["vanilla", "spectral_soft", "scalar_matched"]
    expected = [("noop", "vanilla"), ("restore", "vanilla")] + [
        (p, k) for p in ("smoke", "formal") for k in arms
    ]
    print(
        subprocess.check_output(
            ["sacct", "-XP", "-j", ",".join(sys.argv[1:]), "-o", "JobID,State,ElapsedRaw,AllocTRES"],
            universal_newlines=True,
        )
    )
    continuation = os.environ.get("DRIFT_SMOKE_STAGE")
    if continuation:
        short = Path(continuation)
        subprocess.check_call(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=str(short))
        short_digest = hashlib.sha256((short / "manifest.sha256").read_bytes()).hexdigest()
        require(short_digest == os.environ["DRIFT_SMOKE_DIGEST"], "changed smoke manifest")
        require(digest == os.environ["DRIFT_FORMAL_DIGEST"], "changed formal manifest")
        subprocess.check_call(["sha256sum", "-c", "--quiet",
                               str(Path(os.environ["DRIFT_GATE"]).with_name("analysis.sha256"))])
    previous = os.environ.get("DRIFT_PREVIOUS_STAGE")
    if previous:
        require(continuation and target == "gsn20" and len(runs) in (7, 8), "invalid observer handoff")
        old_stage, old_digest = previous_stage(previous)
    for i, r in enumerate(runs):
        phase, arm = expected[i]
        prior = runs[0] if i == 1 else None
        if continuation and i >= 5:
            prior = runs[i - 3]
        expected_stage = short if continuation and i < 5 else stage
        expected_digest = short_digest if continuation and i < 5 else digest
        if previous and i in (5, 6):
            expected_stage, expected_digest = old_stage, old_digest
        require((r / "source").resolve() == expected_stage.resolve(), "wrong staged source")
        meta = verify(r, phase, arm, expected_digest, source, prior, target)
        if meta.get("ppo_spectrum") or (previous and i == 7):
            verify_ppo(r, meta)
        require(meta["drift_commit"] == (expected_stage / "DRIFT_HEAD").read_text().strip(),
                "inconsistent checkout")
        require(meta["hardware"] == read(runs[0] / "completed.json")["hardware"], "hardware mismatch")
    if len(runs) > 5:
        event = onset(runs[5], source)
        parts = segments(runs[-1], source)
        metrics(parts)
        for part in parts:
            usage = subprocess.check_output(
                ["sacct", "-XnP", "-j", part.name, "-o", "State,ElapsedRaw,AllocTRES"],
                universal_newlines=True,
            )
            (root / "a100/results_s150_s200" / (part.name + ".accounting")).write_text(usage)
        analyze(root, stage, runs)
        print("Vanilla first run of five steps with truncation >=10%", event, flush=True)
        if event is None:
            print("INCONCLUSIVE: no sustained historical truncation signature. Hold treatments.")
            return
    if len(runs) == 8:
        return
    quota = subprocess.check_output(
        ["lfs", "quota", "-u", os.environ["USER"], "/fs1"], universal_newlines=True
    )
    q = next(l.split() for l in quota.splitlines() if l.strip().startswith("/fs1 "))
    require(int(q[3]) - int(q[1]) > 350 * 1024**2, "less than 350 GiB free")
    arm = arms[len(runs) - 5]
    # Keep the same staged training source even if the working tree subsequently moves.
    marker = root / "runs" / ("formal-%s-%s.lock" % (runs[0].name, arm))
    location = (
        ["-p", "gpu5", "-w", "gsn20", "--reservation=" + os.environ["USER"]]
        if target == "gsn20"
        else ["-p", "gpu1", "-w", "gsn1"]
    )
    resume = []
    if continuation:
        resume = ["--resume", runs[len(runs) - 3] / "checkpoints/global_step_156"]
    with marker.open("x") as f:
        jid = submit(
            "drift200-" + arm,
            location
            + [
                "--gpus-per-node=8",
                "--cpus-per-task=64",
                "--mem=800G",
                "-t",
                "7-00:00:00",
            ],
            stage / "scripts/a100_job.sh",
            "train",
            "formal",
            arm,
            "--until",
            "200",
            *resume,
            "--passed",
            *runs[2:5],
        )
        f.write(jid + "\n")
    submit(
        "drift-verify",
        (location if target=="gsn20" else ["-p","gpu5"]) + [
            "-c2",
            "--mem=8G",
            "-t",
            "00:15:00",
            "--dependency=afterok:" + jid,
            "--kill-on-invalid-dep=yes",
        ],
        os.environ["DRIFT_GATE"],
        *sys.argv[1:],
        jid,
    )


if __name__ == "__main__":
    main()
