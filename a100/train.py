"""Prepare a pinned, isolated run. Only the explicit train command launches the 8-GPU actor."""

import argparse
import csv
import json
import hashlib
import os
import runpy
import socket
import subprocess
from dataclasses import asdict
from pathlib import Path

from .audit import summarize
from .filters import Rule, V2
from .site import COMMIT, CONFIG, CONFIG_SHA, RUN, SOURCE, TRAIN_SHA, sha

ARMS = ("vanilla", "spectral_soft", "scalar_matched")
HERE = Path(__file__).resolve().parent
STOPS = {"noop": 152, "restore": 153, "smoke": 156, "formal": 200}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def verify_source(path, initial):
    step = int(path.name.removeprefix("global_step_"))
    actor = path / "actor"
    require(
        read(actor / "fsdp_config.json") == {"FSDP_version": 1, "world_size": 8}, "wrong FSDP layout"
    )
    model = read(actor / "huggingface/config.json")
    require(
        model["tie_word_embeddings"] and (model["vocab_size"], model["hidden_size"]) == (151936, 2560),
        "expected tied Qwen3-4B",
    )
    for rank in range(8):
        for kind in ("model", "optim", "extra_state"):
            require((actor / f"{kind}_world_size_8_rank_{rank}.pt").stat().st_size > 0, "empty shard")
        require((actor / f"filter_state_rank_{rank}.pt").exists() != initial, "wrong sidecar set")
    require((path / "data.pt").stat().st_size > 0, "missing sampler state")
    return step


# Original campaign before adding the S156 -> formal transition.
SMOKE_MANIFEST = "83538ee4cc545a807eb64de87b338337ff6f276044939dfe63870917efaad8de"


ARCHIVED_SMOKE = "4ea915eb487940ce508e05990a086fcba4392f4b7ff5069a07fe417a7051eb24"
ARCHIVED_ARMS = dict(zip(ARMS, ("4108548", "4108549", "4108550")))


def archived_smoke(parent, proof):
    return (
        proof["implementation"] == ARCHIVED_SMOKE
        and parent.name == ARCHIVED_ARMS.get(proof["rule"]["kind"])
        and proof == read(HERE / "evidence/gsn20" / parent.name / "completed.json")
    )


def check_transition(parent, out, prev, rule):
    proof = read(parent / "completed.json")
    require(
        all(proof.get(k) == v for k, v in prev.items())
        and proof["actual_updates"] == 96
        and proof["initial"] and proof["resume_step"] == 150 and proof["stop_step"] == 156
        and proof["resume_source"] == str(SOURCE) and proof["rule"] == rule
        and proof["output"] == str(parent) and proof["phase"] == "smoke"
        and proof["train_sha256"] == TRAIN_SHA and proof["resolved_sha256"] == CONFIG_SHA,
        "incomplete or incompatible S156",
    )
    old = parent / "source/manifest.sha256"
    new = out / "source/manifest.sha256"
    require(sha(old) == proof["implementation"], "unverified smoke manifest")
    if sha(old) != sha(new):
        def invariant(path):
            return [line for line in path.read_bytes().splitlines(True)
                    if line.split()[-1] not in (b"a100/train.py", b"scripts/a100_submit.sh")]
        reviewed = (hashlib.sha256(b"".join(invariant(new))).hexdigest()
                    == "3af205f7e9cf41711f4c213c065116f7d0e0d1979fcb59d29521208b9bb5e29f")
        if archived_smoke(parent, proof):
            # Pin the reviewed diagnostic changes, including filters and adapter.
            require(reviewed, "unreviewed continuation implementation")
            table = parent / "update_metrics.csv"
            require(table.read_bytes() == (HERE / "evidence/gsn20" / parent.name / table.name).read_bytes(),
                    "changed S156 observations")
        else:
            require(sha(old) == SMOKE_MANIFEST, "unknown smoke implementation")
            require(reviewed or invariant(old) == invariant(new), "training implementation changed")
    import torch
    direction = None
    for i in range(8):
        file = parent / f"checkpoints/global_step_156/actor/filter_state_rank_{i}.pt"
        state = torch.load(file, weights_only=True, map_location="cpu")
        v = state["warm"]
        require(
            state["rule"] == rule and state["updates"] == 2496 and state["step"] == 156
            and state["world"] == 8 and isinstance(v, torch.Tensor) and v.shape == (2560,)
            and torch.isfinite(v).all() and abs(v.norm().item() - 1) < 1e-4
            and (direction is None or torch.equal(direction, v)), "wrong S156 filter state",
        )
        direction = v
    return proof["implementation"]


def build(out, phase, kind, resume=None, until=None, *, mask267=False):
    from omegaconf import OmegaConf

    cumulative = kind in V2
    require(not mask267 or (cumulative and resume is None and until is None),
            "mask267 requires a fresh cumulative run from S150")
    require(not cumulative or phase == "formal", "V2 requires formal lineage")
    require(kind in (*ARMS, *V2) and (phase not in ("noop", "restore") or kind == "vanilla"), "invalid arm")
    require(until is None or (phase == "formal" and until in (200, 250, 300)), "invalid endpoint")
    require(phase != "restore" or resume is not None, "restore requires S152 no-op checkpoint")
    require(
        sha(CONFIG) == CONFIG_SHA and sha(RUN / "train.yaml") == TRAIN_SHA,
        "original configuration changed",
    )
    with (HERE / "evidence/checkpoint_inventory.csv").open() as f:
        rows = list(csv.DictReader(f))
    start, end = [
        next(r for r in rows if r["path"] == str(RUN / f"checkpoints/global_step_{i}"))
        for i in (150, 200)
    ]
    require(
        start["checkpoint_stage"] == "pre_anomaly" and not start["error"] and not end["error"],
        "inventory incomplete",
    )
    rate, remainder = divmod(int(end["adam_step"]) - int(start["adam_step"]), 50)
    require(
        not remainder and rate == 16 and int(start["scheduler_epoch"]) == 150,
        "unexpected historical schedule",
    )
    require((out / "source/BASE").read_text().strip() == COMMIT, "wrong checkout")
    initial = resume is None
    src = SOURCE if initial else resume.resolve()
    if not initial:
        from .weights import lineage

        lineage(src)
    step = verify_source(src, initial)
    diagnostic_only = mask267 and kind == "cumulative_diagnostic"
    rule = asdict(Rule(kind, enabled=phase not in ("noop", "restore") and not diagnostic_only))
    stop = until or STOPS[phase]
    if kind == "cumulative_diagnostic" and not mask267:
        require(until is None, "diagnostic ends at S170")
        stop = 170
    require(150 <= step < stop, "no updates remaining")
    digest = sha(out / "source/manifest.sha256")
    smoke_digest = None
    if not initial:
        prev = read(src.parents[1] / "filter_config.json")
        if phase == "formal" and prev["phase"] == "smoke" and step == 156 and stop == 200:
            smoke_digest = check_transition(src.parents[1], out, prev, rule)
        require(
            (smoke_digest or prev["phase"] == phase or (phase == "restore" and prev["phase"] == "noop" and step == 152))
            and prev["rule"] == rule
            and prev["implementation"] == (smoke_digest or digest)
            and prev["resume_step"] < step
            and src.parent.name == "checkpoints",
            "incompatible parent",
        )
    cfg = OmegaConf.load(CONFIG)
    if mask267:
        from .policy_support import check_path
        check_path({"mask267": True}, cfg.actor_rollout_ref.model.use_remove_padding,
                   cfg.actor_rollout_ref.actor.use_fused_kernels)
    cfg.trainer.resume_mode = "resume_path"
    cfg.trainer.resume_from_path = str(src)
    cfg.trainer.default_local_dir = str(out / "checkpoints")
    cfg.trainer.experiment_name = f"eh_{phase}_{kind}_{out.name}"
    if mask267:
        cfg.trainer.experiment_name += "_mask267"
    cfg.actor_rollout_ref.rollout.trace.experiment_name = cfg.trainer.experiment_name
    cfg.ray_kwargs.ray_init._temp_dir = f"/tmp/dapo-ray-{out.name}"
    if phase == "formal":
        cfg.trainer.save_freq = 10
    if cumulative:
        contents = cfg.actor_rollout_ref.actor.checkpoint.save_contents
        require(set(contents) == {"model", "optimizer", "extra", "hf_model"}, "unknown save contents")
        contents.remove("hf_model")
    # Only checkpoint storage, cadence, output/trace paths, restoration and Ray scratch differ.
    require(
        cfg.trainer.total_training_steps == cfg.actor_rollout_ref.actor.optim.total_training_steps == 300
        and cfg.trainer.del_local_ckpt_after_load is False,
        "invalid scheduler or destructive resume",
    )
    meta = dict(
        run_id=cfg.trainer.experiment_name,
        phase=phase,
        output=str(out),
        rule=rule,
        shape=[151936, 2560],
        initial=initial,
        source_checkpoint_step=150,
        checkpoint_stage="pre_anomaly",
        resume_integrity="partial_resume",
        resume_source=str(src),
        resume_step=step,
        stop_step=stop,
        resume_updates=int(start["adam_step"]) + (step - 150) * rate,
        updates_per_step=rate,
        ppo_spectrum=True,
        train_stop_token_ids=[151643, 151645],
        mask267=mask267,
        validation_stop_token_ids=[151643],
        cumulative=cumulative,
        train_sha256=TRAIN_SHA,
        resolved_sha256=CONFIG_SHA,
        code_commit=COMMIT,
        implementation=digest,
        drift_commit=(out / "source/DRIFT_HEAD").read_text().strip(),
        seed=cfg.actor_rollout_ref.actor.fsdp_config.seed,
        threshold_basis="rollout_cumulative" if cumulative else "exploratory_single_update",
        spectral_failure_policy="verified_gram_fallback" if cumulative else "preserve_vanilla_abort_treatment",
    )
    if cumulative:
        require(initial or prev.get("cumulative"), "V2 requires a V2 boundary checkpoint")
        meta["smoke_implementation"] = ARCHIVED_SMOKE
    if smoke_digest:
        meta["smoke_implementation"] = smoke_digest
    return cfg, meta


def gate(out, meta, parents):
    required = {
        "noop": [],
        "restore": [("noop", "vanilla")],
        "smoke": [("restore", "vanilla")],
        "formal": [("smoke", k) for k in ARMS],
    }[meta["phase"]]
    if meta.get("cumulative"):
        require(meta.get("target") == "gsn20" and meta["rule"]["kind"] in V2 and
                (meta["initial"] == (meta["resume_source"] == str(SOURCE))), "bad V2 origin")
    checked = []
    for parent in parents:
        proof = read(parent / "completed.json")
        if meta.get("cumulative"):
            require(archived_smoke(parent, proof), "unverified V2 prerequisites")
        require(
            proof["implementation"] == meta.get("smoke_implementation", meta["implementation"])
            and proof["resolved_sha256"] == CONFIG_SHA
            and proof["hardware"] == meta["hardware"]
            and (proof.get("target", "default") == meta.get("target", "default")
                 or (meta.get("target") == "gsn20" and meta.get("smoke_implementation") == ARCHIVED_SMOKE
                     and archived_smoke(parent, proof)))
            and proof["resume_integrity"] == meta["resume_integrity"],
            "incompatible evidence",
        )
        require(
            proof["stop_step"] == STOPS[proof["phase"]]
            and proof["actual_updates"]
            == (proof["stop_step"] - proof["resume_step"]) * meta["updates_per_step"],
            "incomplete prior stage",
        )
        if meta["phase"] == "restore":
            require(
                Path(meta["resume_source"]) == (parent / "checkpoints/global_step_152").resolve(),
                "wrong no-op snapshot",
            )
        if meta.get("smoke_implementation"):
            require(proof["initial"] and proof["resume_source"] == str(SOURCE)
                    and proof["resume_step"] == 150 and proof["actual_updates"] == 96,
                    "invalid smoke origin")
            if proof["rule"]["kind"] == meta["rule"]["kind"]:
                require(Path(meta["resume_source"]) == (parent / "checkpoints/global_step_156").resolve()
                        and proof["rule"] == meta["rule"], "wrong smoke snapshot")
        checked.append((proof["phase"], proof["rule"]["kind"]))
    require(sorted(checked) == sorted(required), f"expected successful stages {required}")
    require(not (out / "checkpoints").exists(), "fresh output required")


def verify_hardware(devices, phase, target, node, partition):
    require(
        len(devices) == 8
        and len({d.name for d in devices}) == 1
        and all(d.total_memory >= 78 * 2**30 for d in devices),
        "need eight identical 80GB GPUs",
    )
    name = devices[0].name
    if target == "gsn20":
        require(
            node == "gsn20" and partition == "gpu5" and name == "NVIDIA A800-SXM4-80GB",
            "gsn20 campaign requires eight A800-SXM4-80GB GPUs on gsn20",
        )
    else:
        require(
            target == "default"
            and ("A100" in name or (phase != "formal" and partition != "gpu1" and "A800" in name)),
            "A100 required for default formal training",
        )


def main():
    import torch
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=STOPS)
    parser.add_argument("kind", choices=(*ARMS, *V2))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--mask267", action="store_true", help="Align policy logits with the rollout vocabulary")
    parser.add_argument("--until", type=int, choices=(200, 250, 300))
    parser.add_argument("--passed", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    out = Path.cwd()
    cfg, meta = build(out, args.phase, args.kind, args.resume, args.until, mask267=args.mask267)
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    node = socket.gethostname().split(".")[0]
    target = os.environ.get("DRIFT_TARGET", "default")
    verify_hardware(devices, args.phase, target, node, os.environ.get("SLURM_JOB_PARTITION"))
    meta["hardware"] = [d.name for d in devices]
    meta["target"] = target
    import verl

    meta["environment"] = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        verl=verl.__version__,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines(),
        node=node,
    )
    gate(out, meta, args.passed)
    if args.mask267:
        import sys
        subprocess.run([sys.executable, "-m", "unittest", "-v", "a100.tests.test_policy_support",
                        "a100.tests.test_tails", "a100.tests.test_launch.Integration.test_mask267"], check=True)
        subprocess.run([sys.executable, "-m", "a100.policy_support"], check=True)
    file = out / "filter_config.json"
    file.write_text(json.dumps(meta, indent=2))
    os.environ.update(
        DRIFT_FILTER_CONFIG=str(file),
        VERL_FILE_LOGGER_PATH=str(out / "metrics.jsonl"),
        WANDB_DIR=str(out),
        TOKENIZERS_PARALLELISM="false",
    )
    OmegaConf.save(cfg, out / "resolved.yaml", resolve=True)
    entry = runpy.run_path(str(out / "source/experiments/qwen3_4b_reproduction/run.py"))
    try:
        entry["child"](str(out / "resolved.yaml"))
    finally:
        summarize(out)
    stop = meta["stop_step"]
    for step in range(meta["resume_step"] + 1, stop + 1):
        if step == stop or (meta["phase"] == "formal" and step % 10 == 0):
            verify_source(out / f"checkpoints/global_step_{step}", False)
    with (out / "update_metrics.csv").open() as f:
        records = list(csv.DictReader(f))
    count = (stop - meta["resume_step"]) * meta["updates_per_step"]
    require(
        len(records) == count
        and int(records[-1]["global_optimizer_update"]) == meta["resume_updates"] + count,
        "incomplete updates",
    )
    require(
        len(read(out / "restore_ranks.json")) == 8 and (out / "restore_data.json").is_file(),
        "incomplete engine or sampler restore",
    )
    require(
        (out / "restored.jsonl").is_file() and not (out / "failure.jsonl").exists(),
        "missing restore or failure",
    )
    from .ppo_spectrum import verify_steps

    meta["ppo_spectrum_steps"] = verify_steps(out, meta)
    if meta["mask267"]:
        from .policy_support import verify
        verify(out)
        if meta["rule"]["kind"] == "cumulative_diagnostic":
            require(not meta["rule"]["enabled"] and all(
                r["filter_triggered"] == "False" and float(r["norm_actual_minus_proposed"]) == 0
                for r in records), "mask267 diagnostic modified an AdamW candidate")
    meta.update(actual_updates=count, triggers=sum(r["filter_triggered"] == "True" for r in records))
    (out / "completed.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
