"""Read-only spectrum of actual tied FP32 E/H displacement over one PPO step."""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def gram(layout, start, end, split_rows):
    """Reduce U.T @ U. Sum fragments of split rows before their outer products."""
    if start.dtype != torch.float32 or end.dtype != torch.float32:
        raise TypeError("expected FP32 master weight shards")
    n = layout.n
    g = start.new_zeros((n, n), dtype=torch.float64)
    fragments = g.new_zeros((len(split_rows), n))
    lo, hi = layout.start, layout.start + layout.size
    for i, row in enumerate(split_rows):
        a, b = max(lo, row * n), min(hi, (row + 1) * n)
        if b > a:
            ix = slice(a - lo, b - lo)
            fragments[i, a - row * n:b - row * n] = end[ix].double() - start[ix].double()
    # Only complete rows here. Empty shards participate in the same collectives.
    for row in range((lo + n - 1) // n, hi // n, 1024):
        ix = slice(row * n - lo, min(row + 1024, hi // n) * n - lo)
        block = end[ix].double().view(-1, n)
        block.sub_(start[ix].view(-1, n))
        g.addmm_(block.T, block)
    if layout.group is not None:
        if split_rows:
            dist.reduce(fragments, 0, group=layout.group)
        dist.reduce(g, 0, group=layout.group)
        if dist.get_rank() != 0:
            return None
    if split_rows:
        g.addmm_(fragments.T, fragments)
    return g.cpu()


def spectrum(g, previous):
    energy = g.trace().item()
    if not math.isfinite(energy) or energy < 0:
        raise ArithmeticError("invalid PPO displacement")
    if not energy:
        return dict(ppo_energy=0., ppo_norm_fro=0., ppo_sigma1=0., ppo_E1=0., ppo_Erest=0.,
                    ppo_rho=None, ppo_relative_gap=None, ppo_residual=None, ppo_right_cosine=None), None
    eig, vectors = torch.linalg.eigh(g)
    e1 = eig[-1].item()
    v = vectors[:, -1].clone()
    residual = (g @ v - e1 * v).norm().item() / e1
    if not (residual < 1e-9 and math.isclose(energy, eig.sum().item(), rel_tol=1e-10)
            and eig[0].item() >= -1e-10 * energy):
        raise ArithmeticError("PPO Gram decomposition failed verification")
    gap = 1 - eig[-2].item() / e1 if len(eig) > 1 else 1.
    cosine = abs(previous.dot(v).item()) if previous is not None and gap > 1e-10 else None
    return dict(ppo_energy=energy, ppo_norm_fro=math.sqrt(energy), ppo_sigma1=math.sqrt(e1),
                ppo_E1=e1, ppo_Erest=max(0., energy-e1), ppo_rho=min(1., e1/energy),
                ppo_relative_gap=gap, ppo_residual=residual, ppo_right_cosine=cosine), v


class StepSpectrum:
    def __init__(self, layout, splits, root, width, resume_step, resume_updates):
        self.layout, self.splits, self.root = layout, splits, Path(root)
        self.width, self.step, self.last = width, resume_step + 1, resume_updates
        self.start = self.previous = None
        self.norms = []

    @torch.no_grad()
    def observe(self, row, old, actual):
        if row["ppo_outer_step"] != self.step or row["global_optimizer_update"] != self.last + 1:
            raise RuntimeError("non-contiguous PPO displacement records")
        if self.start is None:
            self.start = old  # Adapter.before already made a private FP32 clone.
        self.norms.append(row["norm_fro_actual"])
        self.last += 1
        if len(self.norms) < self.width:
            return
        begin = time.perf_counter()
        g = gram(self.layout, self.start, actual, self.splits)
        self.start = None
        if g is not None:
            info, v = spectrum(g, self.previous)
            path = math.fsum(self.norms)
            ss = math.fsum(x*x for x in self.norms)
            # Weighted mean pairwise cosine. Independent of the singular vectors.
            pairs = 2 * math.fsum(a*b for i, a in enumerate(self.norms) for b in self.norms[:i])
            info.update(ppo_outer_step=self.step, rollout_version=self.step - 1,
                        first_update=self.last-self.width+1, last_update=self.last,
                        updates=self.width, ppo_path_length=path, ppo_sum_sq=ss,
                        ppo_net_over_path=info["ppo_norm_fro"]/path if path else None,
                        ppo_coherence=(info["ppo_energy"]-ss)/pairs if pairs else None,
                        right_file=None)
            if v is not None:
                info["right_file"] = f"ppo_right_{self.step}.npy"
                with (self.root / info["right_file"]).open("xb") as f:
                    np.save(f, v.numpy(), allow_pickle=False)
            self.previous = v if v is not None and info["ppo_relative_gap"] > 1e-10 else None
            info["ppo_analysis_ms"] = 1000 * (time.perf_counter() - begin)
            with (self.root / "ppo_spectrum.jsonl").open("a") as f:
                f.write(json.dumps(info, allow_nan=False) + "\n")
            with (self.root / "ppo_spectrum.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(info), lineterminator="\n")
                if not f.tell():
                    writer.writeheader()
                writer.writerow(info)
        self.norms.clear()
        self.step += 1


def verify_steps(root, meta):
    rows = list(map(json.loads, (root / "ppo_spectrum.jsonl").read_text().splitlines()))
    width = meta["updates_per_step"]
    if len(rows) != meta["stop_step"] - meta["resume_step"]:
        raise ValueError("incomplete PPO spectrum")
    for i, row in enumerate(rows):
        step = meta["resume_step"] + i + 1
        last = meta["resume_updates"] + (i+1)*width
        if (row["ppo_outer_step"], row["rollout_version"], row["updates"], row["first_update"],
                row["last_update"]) != (step, step-1, width, last-width+1, last):
            raise ValueError("invalid PPO boundary")
        if row["ppo_energy"]:
            v = np.load(root / row["right_file"], allow_pickle=False)
            if not (v.shape == (meta["shape"][1],) and np.isclose(np.linalg.norm(v), 1)
                    and row["ppo_residual"] < 1e-9):
                raise ValueError("invalid PPO eigensystem")
    return len(rows)
