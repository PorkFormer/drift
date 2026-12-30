"""Checks after native load. No engine, optimizer, loader or RNG mutation."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def check_moments(optimizer, saved):
    loaded = optimizer.state_dict()
    if (
        saved["param_groups"] != loaded["param_groups"]
        or saved["state"].keys() != loaded["state"].keys()
    ):
        raise ValueError("Adam parameter groups changed on restore")
    for key, state in loaded["state"].items():
        for field in ("step", "exp_avg", "exp_avg_sq"):
            source = saved["state"][key][field]
            actual = state[field]
            if actual.dtype != source.dtype or not torch.equal(actual.cpu(), source.cpu()):
                raise ValueError(f"Adam restore mismatch {key} {field}")


def check_extra(saved, rng, schedule):
    if saved["lr_scheduler"] != schedule or rng.keys() != saved["rng"].keys():
        raise ValueError("scheduler or RNG set mismatch")
    for key, source in saved["rng"].items():
        if key == "numpy":
            np.testing.assert_equal(source, rng[key])
        elif key == "random":
            if source != rng[key]:
                raise ValueError("Python RNG mismatch")
        elif not torch.equal(source, rng[key]):
            raise ValueError(f"{key} RNG mismatch")


def check_engine(engine, path, cfg, step):
    adapter = engine.eh
    world = dist.get_world_size()
    rank = dist.get_rank()
    extra = torch.load(
        Path(path) / f"extra_state_world_size_{world}_rank_{rank}.pt",
        map_location="cpu",
        weights_only=False,
    )
    rng = engine.checkpoint_manager.get_rng_state()
    check_extra(extra, rng, engine.lr_scheduler.state_dict())
    adapter.local()
    states = engine.optimizer.state
    complete = all(
        all(state[k].shape == p.shape and state[k].dtype == p.dtype for k in ("exp_avg", "exp_avg_sq"))
        for p, state in states.items()
    )
    receipt = dict(
        rank=rank,
        updates=adapter.updates,
        epoch=engine.lr_scheduler.last_epoch,
        rng=sorted(rng),
        states=len(states),
        moments=complete,
        fp32_master=adapter.flat.dtype == torch.float32,
        offset=adapter.layout.start,
        elements=adapter.layout.size,
        tied=True,
    )
    receipts = [None] * world
    dist.all_gather_object(receipts, receipt)
    if not all(
        r["updates"] == cfg["resume_updates"]
        and r["epoch"] == step
        and r["moments"]
        and r["fp32_master"]
        for r in receipts
    ):
        raise ValueError("inconsistent restored shards")
    if not rank:
        (adapter.root / "restore_ranks.json").write_text(json.dumps(receipts, indent=2))


def cursor(data):
    sampler = data["_snapshot"]["_main_snapshot"]["_sampler_iter_state"]
    n = sampler["samples_yielded"]
    if data["_steps_since_snapshot"] != 0 or sampler["sampler_iter_state"]["yielded"] != n:
        raise ValueError("inconsistent sampler snapshot")
    return n


def first_batch(loader, cfg, size):
    path = Path(cfg["resume_source"]) / "data.pt"
    saved = cursor(torch.load(path, map_location="cpu", weights_only=False))
    actual = cursor(loader.state_dict())
    if actual != saved + size or (cfg["initial"] and saved != 109056):
        raise ValueError(f"sampler cursor mismatch: {saved} -> {actual}")
    (Path(cfg["output"]) / "restore_data.json").write_text(
        json.dumps(dict(saved_samples=saved, first_batch_size=size, actual_samples=actual))
    )


def check_replica(model, embedding, rank, world):
    """Qwen3 TP shards without vocab padding. Compare before IPC buffers are reused."""
    actual = model.model.embed_tokens.weight
    if world != 2 or embedding.shape[0] % world or rank not in range(world):
        raise ValueError("unexpected rollout partition")
    expected = embedding.chunk(world, dim=0)[rank]
    if actual.data_ptr() != model.lm_head.weight.data_ptr():
        raise ValueError("untied rollout E/H")
    if not torch.equal(actual, expected.to(actual)):
        raise ValueError("rollout E/H differs from incoming actor weights")


def audit_bucket(model, weights):
    from .runtime import config

    if config()["phase"] == "formal" and not config().get("cumulative"):
        return False
    for name, tensor in weights:
        if name == "model.embed_tokens.weight":
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            rank = get_tensor_model_parallel_rank()
            check_replica(model, tensor, rank, get_tensor_model_parallel_world_size())
            print("ROLLOUT_REPLICA_PASS", rank, tuple(tensor.shape), flush=True)
            return True
    return False
