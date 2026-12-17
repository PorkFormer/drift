"""Bridge shared by the patched engine and the Ray DAPO driver."""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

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
    return adapter


def restore(engine, path):
    cfg = config()
    step = int(Path(path).parent.name.split("_")[-1])
    if Path(path).resolve() != (Path(cfg["resume_source"]) / "actor").resolve():
        raise ValueError("unexpected checkpoint")
    adapter = engine.eh
    adapter.restore(path, step, initial=cfg["initial"])
    if engine.lr_scheduler.last_epoch != step or adapter.updates != cfg["resume_updates"]:
        raise ValueError("scheduler or Adam state incompatible")


def at_end(step):
    return step == config()["stop_step"]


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
    groups = {}
    valid = ((batch.batch["advantages"] != 0) & batch.batch["response_mask"].bool()).any(-1)
    for uid, nonzero in zip(batch.non_tensor_batch["uid"], valid.tolist(), strict=True):
        groups[uid] = groups.get(uid, False) or nonzero
    meta = {
        k: cfg[k] for k in ("run_id", "source_checkpoint_step", "checkpoint_stage", "resume_integrity")
    }
    meta.update(
        actor_entropy=metrics["actor/entropy"],
        train_reward=metrics["critic/rewards/mean"],
        response_length_mean=metrics["response_length/mean"],
        truncation_rate=metrics["response_length/clip_ratio"],
        nonzero_advantage_group_rate=sum(groups.values()) / len(groups),
    )
    dest = root / "update_metrics.csv"
    with Path(__file__).with_name("update_metrics_columns.csv").open() as schema:
        fields = [r["column"] for r in csv.DictReader(schema)]
    fields += [
        "filter_ms",
        "collectives",
        "collective_ms",
        "collective_bytes",
        "power_iterations",
        "write_error_bound",
    ]
    with dest.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if not stream.tell():
            writer.writeheader()
        writer.writerows(dict(r, **meta) for r in rows)
