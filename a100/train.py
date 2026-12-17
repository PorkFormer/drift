"""Prepare a pinned, isolated run. Only the explicit train command launches the 8-GPU actor."""

import argparse
import csv
import json
import os
import runpy
from dataclasses import asdict
from pathlib import Path

from .audit import summarize
from .filters import Rule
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


def build(out, phase, kind, resume=None, until=None):
    from omegaconf import OmegaConf

    require(kind in ARMS and (phase not in ("noop", "restore") or kind == "vanilla"), "invalid arm")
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
    rule = asdict(Rule(kind, enabled=phase not in ("noop", "restore")))
    stop = until or STOPS[phase]
    require(150 <= step < stop, "no updates remaining")
    digest = sha(out / "source/manifest.sha256")
    if not initial:
        prev = read(src.parents[1] / "filter_config.json")
        require(
            (prev["phase"] == phase or (phase == "restore" and prev["phase"] == "noop" and step == 152))
            and prev["rule"] == rule
            and prev["implementation"] == digest
            and prev["resume_step"] < step
            and src.parent.name == "checkpoints",
            "incompatible parent",
        )
    cfg = OmegaConf.load(CONFIG)
    cfg.trainer.resume_mode = "resume_path"
    cfg.trainer.resume_from_path = str(src)
    cfg.trainer.default_local_dir = str(out / "checkpoints")
    cfg.trainer.experiment_name = f"eh_{phase}_{kind}_{out.name}"
    cfg.actor_rollout_ref.rollout.trace.experiment_name = cfg.trainer.experiment_name
    cfg.ray_kwargs.ray_init._temp_dir = f"/tmp/dapo-ray-{out.name}"
    if phase == "formal":
        cfg.trainer.save_freq = 10
    # Only checkpoint cadence, output/trace paths, restoration and Ray scratch differ.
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
        train_sha256=TRAIN_SHA,
        resolved_sha256=CONFIG_SHA,
        code_commit=COMMIT,
        implementation=digest,
        drift_commit=(out / "source/DRIFT_HEAD").read_text().strip(),
        seed=cfg.actor_rollout_ref.actor.fsdp_config.seed,
        threshold_basis="exploratory_single_update",
        spectral_failure_policy="preserve_vanilla_abort_treatment",
    )
    return cfg, meta


def gate(out, meta, parents):
    required = {
        "noop": [],
        "restore": [("noop", "vanilla")],
        "smoke": [("restore", "vanilla")],
        "formal": [("smoke", k) for k in ARMS],
    }[meta["phase"]]
    checked = []
    for parent in parents:
        proof = read(parent / "completed.json")
        require(
            proof["implementation"] == meta["implementation"]
            and proof["resolved_sha256"] == CONFIG_SHA
            and proof["hardware"] == meta["hardware"]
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
        checked.append((proof["phase"], proof["rule"]["kind"]))
    require(sorted(checked) == sorted(required), f"expected successful stages {required}")
    require(not (out / "checkpoints").exists(), "fresh output required")


def main():
    import torch
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=STOPS)
    parser.add_argument("kind", choices=ARMS)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--until", type=int, choices=(200, 250, 300))
    parser.add_argument("--passed", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    out = Path.cwd()
    cfg, meta = build(out, args.phase, args.kind, args.resume, args.until)
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    require(
        len(devices) == 8
        and len({d.name for d in devices}) == 1
        and all(d.total_memory >= 78 * 2**30 for d in devices)
        and ("A100" in devices[0].name or (args.phase != "formal" and "A800" in devices[0].name)),
        "8 x A100 80GB required (8 x A800 80GB allowed for short tests only)",
    )
    meta["hardware"] = [d.name for d in devices]
    gate(out, meta, args.passed)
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
    verify_source(out / f"checkpoints/global_step_{stop}", False)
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
    meta.update(actual_updates=count, triggers=sum(r["filter_triggered"] == "True" for r in records))
    (out / "completed.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
