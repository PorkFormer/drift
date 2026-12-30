"""Bridge shared by the patched engine and the Ray DAPO driver."""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

from . import tails
from .adapter import Adapter
from .filters import Rule


@lru_cache
def config():
    return json.loads(Path(os.environ["DRIFT_FILTER_CONFIG"]).read_text())


def attach(engine):
    if engine.optimizer is None:
        return None
    cfg = config()
    adapter = Adapter(engine.module, engine.optimizer, Rule(**cfg["rule"]), cfg["output"])
    if [adapter.layout.m, adapter.layout.n] != cfg["shape"]:
        raise RuntimeError("unexpected embedding shape")
    if cfg.get("cumulative"):
        from .cumulative import Reference
        adapter.reference = Reference(adapter.root, cfg["updates_per_step"], cfg["resume_step"], cfg["resume_updates"])
    if cfg.get("ppo_spectrum"):
        from .ppo_spectrum import StepSpectrum

        adapter.ppo = StepSpectrum(adapter.layout, adapter.layout.split_rows, adapter.root,
                                   cfg["updates_per_step"], cfg["resume_step"], cfg["resume_updates"])
    return adapter


def restore(engine, path):
    cfg = config()
    step = int(Path(path).parent.name.split("_")[-1])
    if Path(path).resolve() != (Path(cfg["resume_source"]) / "actor").resolve():
        raise ValueError("unexpected checkpoint")
    adapter = engine.eh
    adapter.restore(path, step, initial=cfg["initial"])
    from .restore import check_engine

    check_engine(engine, path, cfg, step)


def first_batch(loader, size):
    from .restore import first_batch as check_cursor

    check_cursor(loader, config(), size)


def at_end(step):
    return step == config()["stop_step"]


def actor_boundary(trainer, batch):
    cfg = config()
    if not cfg.get("cumulative"):
        return
    step = int(trainer.global_steps)
    actual = trainer._validate_rollout_policy_version(batch)
    published = int(trainer._rollout_policy_version)
    if not (actual == published == step-1 and cfg["resume_step"] < step <= cfg["stop_step"]):
        raise ValueError("wrong rollout version or actor step")
    updates = cfg["resume_updates"] + (step-1-cfg["resume_step"])*cfg["updates_per_step"]
    with (Path(cfg["output"]) / f"behavior_{step}.json").open("x") as f:
        json.dump(dict(step=step, actual=actual, published=published, updates=updates), f)


def record(step, metrics, batch):
    cfg = config()
    root = Path(cfg["output"])
    rows = [
        r
        for r in map(json.loads, (root / "updates.jsonl").read_text().splitlines())
        if r["ppo_outer_step"] == step
    ]
    expected = cfg["resume_updates"] + (step - cfg["resume_step"]) * cfg["updates_per_step"]
    if (
        len(rows) != cfg["updates_per_step"]
        or any(r["optimizer_step_skipped"] for r in rows)
        or [r["global_optimizer_update"] for r in rows]
        != list(range(expected - len(rows) + 1, expected + 1))
    ):
        raise RuntimeError("unmatched update budget or skipped Adam step; see updates.jsonl")
    if cfg.get('cumulative') and 'train/num_gen_batches' in metrics:
        tails.finish(cfg, step, metrics)
    groups = {}
    valid = ((batch.batch["advantages"] != 0) & batch.batch["response_mask"].bool()).any(-1)
    for uid, nonzero in zip(batch.non_tensor_batch["uid"], valid.tolist(), strict=True):
        groups[uid] = groups.get(uid, False) or nonzero
    meta = {
        k: cfg[k] for k in ("run_id", "source_checkpoint_step", "checkpoint_stage", "resume_integrity")
    }
    meta.update(
        actor_loss=metrics["actor/loss"],
        actor_entropy=metrics["actor/entropy"],
        train_reward=metrics["critic/rewards/mean"],
        response_length_mean=metrics["response_length/mean"],
        truncation_rate=metrics["response_length/clip_ratio"],
        nonzero_advantage_group_rate=sum(groups.values()) / len(groups),
    )
    dest = root / "update_metrics.csv"
    with Path(__file__).with_name("update_metrics_columns.csv").open() as schema:
        fields = [r["column"] for r in csv.DictReader(schema)]
    if cfg.get("cumulative"):
        if metrics["training/rollout_policy_version"] != step-1 or any(
            r["minibatch_index"] != i or r["reference_initialization_step"] != step
            or r["rollout_policy_version"] != step-1 or r["reference_adam_step"] != expected-len(rows)
            for i, r in enumerate(rows, 1)
        ):
            raise RuntimeError("invalid reference history")
        fields += sorted(set(rows[0]) - set(fields))
    with dest.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if not stream.tell():
            writer.writeheader()
        writer.writerows(dict(r, **meta) for r in rows)
