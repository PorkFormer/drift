"""FSDP1 post-step adapter. Never invokes optimizer, scaler or scheduler."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from .filters import V2, Slice, filter_update


def target(model, optimizer):
    if not isinstance(model, FSDP) or not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("requires FSDP1 + native AdamW")
    emb = model.module.get_input_embeddings()
    head = model.module.get_output_embeddings()
    matches = []
    for unit in FSDP.fsdp_modules(model):
        handle = unit._handle
        if handle is None:
            continue
        flat = handle.flat_param
        for i, info in enumerate(flat._param_infos):
            if info.module is not emb or info.param_name != "weight":
                continue
            tied = any(
                s.module is head
                and s.param_name == "weight"
                and s.prim_module is emb
                and s.prim_param_name == "weight"
                for s in flat._shared_param_infos
            )
            if not tied or unit._use_orig_params or not handle.uses_sharded_strategy:
                raise ValueError("expected tied E/H with use_orig_params=False and sharding")
            shard = flat._shard_param_infos[i]
            start, size, offset = (
                (shard.intra_param_start_idx, shard.numel_in_shard, shard.offset_in_shard)
                if shard.in_shard
                else (0, 0, 0)
            )
            shape = tuple(flat._shapes[i])
            matches.append((flat, offset, Slice(start, size, shape, unit.process_group)))
    if len(matches) != 1:
        raise ValueError(f"expected one shared E/H, found {len(matches)}")
    flat, offset, layout = matches[0]
    groups = [g for g in optimizer.param_groups for p in g["params"] if p is flat]
    if len(groups) != 1 or flat.dtype != torch.float32:
        raise ValueError("optimizer must own the unique FP32 flat parameter")
    if dist.get_world_size(layout.group) != dist.get_world_size():
        raise ValueError("hybrid sharding unsupported")
    entries = [None] * dist.get_world_size()
    dist.all_gather_object(entries, (layout.start, layout.size, layout.m, layout.n))
    cursor = 0
    for first, length, m, n in entries:
        if (m, n) != (layout.m, layout.n) or (length and cursor != first):
            raise ValueError(f"inconsistent E/H partition {entries}")
        cursor += length
    if cursor != layout.m * layout.n:
        raise ValueError("E/H coverage incomplete")
    layout.split_rows = sorted({a // layout.n for a, size, _, _ in entries if size and a % layout.n})
    return flat, offset, layout


class Adapter:
    def __init__(self, model, optimizer, rule, root):
        self.flat, self.offset, self.layout = target(model, optimizer)
        self.optimizer, self.rule = optimizer, rule
        self.root = Path(root)
        self.rank = dist.get_rank()
        self.warm = None
        self.updates = self.counter()
        self.outer = 1
        self.pending = None
        self.ppo = None
        self.reference = None

    def counter(self):
        state = self.optimizer.state.get(self.flat, {})
        return int(state["step"].item()) if "step" in state else 0

    def local(self):
        p = self.flat
        if (
            p.dtype != torch.float32
            or p.data_ptr() != p._local_shard.data_ptr()
            or p.numel() != p._local_shard.numel()
        ):
            raise RuntimeError("optimizer and FSDP FP32 shard diverged")
        return p.detach().narrow(0, self.offset, self.layout.size)

    @torch.no_grad()
    def before(self):
        if self.pending is not None or self.counter() != self.updates:
            raise RuntimeError("stale optimizer counter")
        if self.flat.is_cuda:
            torch.cuda.synchronize()
        self.started = time.perf_counter()
        self.pending = self.local().clone()
        if self.rule.kind in V2:
            if self.reference is None:
                raise ValueError("missing behavior boundary")
            self.reference.begin(self.outer, self.updates, self.pending)
        # Optimizer.load_state_dict replaces the group dictionaries.
        (group,) = [g for g in self.optimizer.param_groups for p in g["params"] if p is self.flat]
        self.lr = float(group["lr"])

    @torch.no_grad()
    def after(self):
        old, self.pending = self.pending, None
        if old is None:
            raise RuntimeError("missing pre-step snapshot")
        actual = self.local()
        # Don't enter a spectral collective on only a subset of ranks.
        count = self.counter()
        advance = count - self.updates
        changed = actual.new_tensor([advance, advance**2], dtype=torch.int64)
        total, squares = self.layout.reduce(changed).tolist()
        if total != squares or total not in (0, dist.get_world_size()):
            raise RuntimeError("optimizer steps disagree across ranks")
        row = dict(
            ppo_outer_step=self.outer,
            global_optimizer_update=count,
            optimizer_update_before=self.updates,
            optimizer_update_after=count,
            status="skipped" if not advance else "pending",
            spectrum_scope="single_optimizer_update_estimate",
            optimizer_step_skipped=not advance,
            filter_kind=self.rule.kind,
            lr=self.lr,
        )
        if not advance:
            if not torch.equal(old, actual):
                raise RuntimeError("skipped step changed weights")
        else:
            begin = time.perf_counter()
            try:
                if self.reference is not None:
                    from .cumulative import apply
                    info, warm = apply(self.layout, old, actual, self.reference.weight, self.rule,
                                       self.warm, count, self.reference.index == 0)
                    row.update(info, **self.reference.advance(count))
                    row["filter_ms"] = 1000 * (time.perf_counter() - begin)
                else:
                    delta = actual - old
                    accepted, info, warm = filter_update(self.layout, delta, self.rule, self.warm, count)
                    if info["filter_triggered"]:
                        actual.copy_(old + accepted)
                    written = actual - old
                    error = self.layout.norm(written - accepted)
                    # Bound rounding by FP32 storage precision, not by update magnitude.
                    bound = torch.finfo(actual.dtype).eps * self.layout.norm(actual)
                    if not error <= bound:
                        raise ArithmeticError(f"write error {error} > {bound}")
                    row.update(
                        info,
                        norm_fro_actual=self.layout.norm(written),
                        norm_actual_minus_proposed=self.layout.norm(written - delta)
                        if info["filter_triggered"]
                        else error,
                        spectral_nonconvergence=info["status"] == "spectral_nonconvergence",
                        write_error_fro=error,
                        write_error_bound=bound,
                        filter_ms=1000 * (time.perf_counter() - begin),
                    )
                    del delta, written, accepted
            except ArithmeticError as exc:
                row.update(status="write_or_numeric_failure", error=str(exc))
                row.update(getattr(exc, "info", {}))
                row.update(self.layout.stats())
                self.log("failure", row)
                raise
            self.warm, self.updates = warm, count
        row.update(self.layout.stats())
        row.update(
            update_walltime_ms=1000 * (time.perf_counter() - self.started),
            peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2**20 if actual.is_cuda else 0.0,
        )
        self.log("updates", row)
        if self.ppo is not None and advance:
            self.ppo.observe(row, old, actual)
        return row

    def log(self, name, row):
        if self.rank == 0:
            with (self.root / f"{name}.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def sidecar(self, path):
        return Path(path) / f"filter_state_rank_{self.rank}.pt"

    def finish_actor(self):
        if self.reference is not None:
            self.reference.finish(self.outer, self.counter())

    def save(self, path, step):
        if self.reference is not None and (self.reference.weight is not None
                                           or self.reference.completed != step):
            raise ValueError("mid-PPO checkpoints unsupported")
        if self.updates != self.counter() or step != self.outer:
            raise ValueError("checkpoint boundary mismatch")
        file = self.sidecar(path)
        tmp = file.with_suffix(".tmp")
        torch.save(
            dict(
                rule=asdict(self.rule),
                updates=self.updates,
                step=step,
                warm=self.warm,
                world=dist.get_world_size(),
            ),
            tmp,
        )
        tmp.replace(file)

    def restore(self, path, step, initial=False):
        self.updates = self.counter()
        counts = {int(s["step"].item()) for s in self.optimizer.state.values()}
        if counts != {self.updates} or len(self.optimizer.state) != sum(
            len(g["params"]) for g in self.optimizer.param_groups
        ):
            raise ValueError("Adam state mismatch")
        if initial:
            if self.sidecar(path).exists():
                raise ValueError("cannot reset an existing filter")
            self.warm = None
        else:
            state = torch.load(self.sidecar(path), weights_only=True, map_location="cpu")
            if (state["rule"], state["updates"], state["step"], state["world"]) != (
                asdict(self.rule),
                self.updates,
                step,
                dist.get_world_size(),
            ):
                raise ValueError("incompatible filter checkpoint")
            self.warm = state["warm"]
        if self.reference is not None and (self.reference.completed != step or
                                           self.reference.last != self.updates or self.reference.weight is not None):
            raise ValueError("wrong V2 resume boundary")
        self.outer = step + 1
        self.log(
            "restored",
            dict(
                path=str(path),
                step=step,
                updates=self.updates,
                initial=initial,
                dtype=str(self.flat.dtype),
                shape=[self.layout.m, self.layout.n],
            ),
        )
