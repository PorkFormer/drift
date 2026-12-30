"""Global E/H operators on disjoint contiguous slices of a row-major matrix."""

import time
from dataclasses import dataclass
from math import isfinite, sqrt

import torch
import torch.distributed as dist
import torch.nn.functional as F


from .v2_audit import ARMS as V2


@dataclass(frozen=True)
class Rule:
    kind: str
    enabled: bool = True
    tau: float = 0.8
    alpha: float = 0.5
    sigma_floor: float = 0.0
    iterations: int = 64
    tolerance: float = 1e-4
    seed: int = 20261217

    def __post_init__(self):
        if self.kind not in ("vanilla", "scalar_matched", "spectral_soft", "uniform_half", *V2):
            raise ValueError("unknown first-stage filter")
        if not (0.5 <= self.tau < 1 and 0 <= self.alpha <= 1 and 0 <= self.sigma_floor < float("inf")):
            raise ValueError("invalid cap parameters")
        if self.iterations < 1 or not 0 < self.tolerance <= 0.01:
            raise ValueError("invalid power iteration parameters")


class Slice:
    """All ranks, including empty ones, participate in every reduction."""

    def __init__(self, start, size, shape, group=None):
        self.start, self.size = start, size
        self.m, self.n = shape
        if min(shape) < 1 or not 0 <= start <= start + size <= self.m * self.n:
            raise ValueError("bad shard bounds")
        self.first, self.left = divmod(start, self.n)
        self.rows = (self.left + size + self.n - 1) // self.n if size else 0
        self.group = group
        self.calls = self.bytes = 0
        self.events = []
        self.cpu_ms = 0.0

    def reduce(self, x):
        if self.group is not None:
            self.calls += 1
            self.bytes += x.numel() * x.element_size()
            if x.is_cuda:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
            else:
                start = time.perf_counter()
            dist.all_reduce(x, group=self.group)
            if x.is_cuda:
                b.record()
                self.events.append((a, b))
            else:
                self.cpu_ms += 1000 * (time.perf_counter() - start)
        return x

    def stats(self):
        if self.events:
            self.events[-1][1].synchronize()
        ms = self.cpu_ms + sum(a.elapsed_time(b) for a, b in self.events)
        result = dict(collectives=self.calls, collective_bytes=self.bytes, collective_ms=ms)
        self.events.clear()
        self.calls = self.bytes = self.cpu_ms = 0
        return result

    def matrix(self, flat):
        if flat.numel() != self.size:
            raise ValueError("wrong local length")
        if not self.size:
            return flat.view(0, self.n)
        if self.left or self.size % self.n:
            flat = F.pad(flat, (self.left, self.rows * self.n - self.left - self.size))
        return flat.view(self.rows, self.n)

    def mv(self, matrix, v):
        y = v.new_zeros(self.m)
        y.narrow(0, self.first, self.rows).copy_(matrix @ v)
        return self.reduce(y)

    def tmv(self, matrix, u):
        return self.reduce(matrix.T @ u.narrow(0, self.first, self.rows))

    def outer(self, u, v):
        if not self.size:
            return v.new_empty(0)
        product = torch.outer(u.narrow(0, self.first, self.rows), v)
        return product.flatten().narrow(0, self.left, self.size)

    def norm(self, x):
        # Accumulate in FP64 without a full double copy.
        return self.reduce(torch.linalg.vector_norm(x, dtype=torch.float64).square()).sqrt().item()


class FilterFailure(ArithmeticError):
    """Structured, safe to log even for a nonfinite tensor."""

    def __init__(self, status, reason, iterations=0, residual=None):
        super().__init__(reason)
        self.info = dict(
            status=status,
            failure_reason=reason,
            spectral_estimation_valid=False,
            power_iterations=iterations,
            spectral_estimation_residual=residual,
            filter_triggered=False,
        )


def top_one(layout, matrix, rule, warm, update):
    """Use a private random restart even when a previous direction is available."""
    gen = torch.Generator(device=matrix.device).manual_seed(rule.seed + update)
    seed = torch.randn(layout.n, generator=gen, device=matrix.device, dtype=matrix.dtype)
    # Avoid a stale eigenvector orthogonal to a newly dominant direction.
    v = F.normalize(seed, dim=0)
    if warm is not None:
        v = F.normalize(warm.to(v) + 0.05 * v, dim=0)
    for i in range(1, rule.iterations + 1):
        y = layout.mv(matrix, v)
        sigma = y.norm()
        if not sigma.isfinite() or sigma <= 0:
            raise FilterFailure("spectral_nonconvergence", "invalid singular estimate", i)
        u = y / sigma
        w = layout.tmv(matrix, u)
        residual = (w - sigma * v).norm().div(sigma).item()
        if residual <= rule.tolerance and i >= min(3, rule.iterations):
            return sigma.item(), u, v, residual, i
        v = F.normalize(w, dim=0)
    raise FilterFailure(
        "spectral_nonconvergence",
        "residual tolerance not reached",
        i,
        residual if isfinite(residual) else None,
    )


@torch.no_grad()
def filter_update(layout, delta, rule, warm=None, update=0):
    """Return accepted local delta, diagnostics and next warm start. Identity aliases delta."""
    if rule.kind in V2:
        raise ValueError("V2 requires a verified rollout reference")
    norm = layout.norm(delta)
    if not isfinite(norm):
        raise FilterFailure("nonfinite_proposal", "non-finite optimizer proposal")
    info = dict(
        status="disabled" if not rule.enabled or rule.alpha == 0 else "zero_update",
        spectral_estimation_valid=None,
        failure_reason=None,
        power_iterations=0,
        norm_fro_proposed=norm,
        norm_fro_filtered=norm,
        filter_triggered=False,
        reduction_sigma1=0.0,
        reduction_fraction=0.0,
    )
    if not norm or not rule.enabled or rule.alpha == 0:
        return delta, info, warm
    if rule.kind == "uniform_half":
        info.update(
            status="filtered",
            norm_fro_filtered=0.5 * norm,
            filter_triggered=True,
            reduction_fraction=0.5,
        )
        return delta * 0.5, info, warm
    try:
        sigma, u, v, residual, iters = top_one(layout, layout.matrix(delta), rule, warm, update)
    except FilterFailure as exc:
        # A failed estimate must never become a clipping direction or a normal no-trigger.
        exc.info["norm_fro_proposed"] = norm
        if rule.kind != "vanilla":
            raise
        info.update(exc.info)
        return delta, info, warm
    rho = (sigma / norm) ** 2
    tail = max(0.0, norm**2 - sigma**2)
    direction = None
    if rho > 0.95:
        direction = layout.outer(u, v)
        tail = layout.norm(torch.add(delta, direction, alpha=-sigma)) ** 2
    cap = max(rule.sigma_floor, sqrt(rule.tau / (1 - rule.tau) * tail))
    cut = rule.alpha * max(0.0, sigma - cap)
    info.update(
        status="diagnostic" if rule.kind == "vanilla" else "no_trigger",
        spectral_estimation_valid=True,
        norm_spectral_minus_scalar=0.0,
        sigma1_proposed=sigma,
        E1_proposed=sigma**2,
        Erest_proposed=tail,
        rho_proposed=rho,
        sigma1_filtered=sigma,
        rho_filtered=rho,
        spectral_estimation_residual=residual,
        power_iterations=iters,
    )
    if not cut:
        return delta, info, v
    # Measure both counterfactuals on exactly this local proposal and direction.
    if direction is None:
        direction = layout.outer(u, v)
    scale = sqrt(tail + (sigma - cut) ** 2) / norm
    if not 0 <= scale <= 1:
        raise ArithmeticError(f"invalid matched scale {scale}")
    spectral = torch.add(delta, direction, alpha=-cut)
    scalar = delta * scale
    info["norm_spectral_minus_scalar"] = layout.norm(spectral - scalar)
    if rule.kind == "vanilla":
        return delta, info, v
    if rule.kind == "scalar_matched":
        accepted = scalar
        cut = sigma * (1 - scale)
    else:
        accepted = spectral
    final = layout.norm(accepted)
    info.update(
        status="filtered",
        filter_triggered=True,
        reduction_sigma1=cut,
        reduction_fraction=cut / sigma,
        norm_fro_filtered=final,
        sigma1_filtered=sigma - cut,
        rho_filtered=((sigma - cut) / final) ** 2 if final else None,
    )
    return accepted, info, v


class RightBudget:
    """Phase II only. reference is W_ref @ v, sufficient for exact remeasurement."""

    def __init__(self, layout, v, reference, z, radius):
        if (
            not 0 <= radius < float("inf")
            or v.shape != (layout.n,)
            or not torch.isclose(
                v.double().norm(), v.new_tensor(1.0, dtype=torch.float64), rtol=1e-6, atol=1e-9
            )
        ):
            raise ValueError("expected a fixed unit direction and finite radius")
        if (
            reference.shape != (layout.m,)
            or z.shape != reference.shape
            or not (torch.isfinite(reference).all() and torch.isfinite(z).all())
        ):
            raise ValueError("invalid budget state")
        self.layout, self.radius = layout, radius
        self.v, self.reference, self.z = (x.detach().clone() for x in (v, reference, z))

    @classmethod
    def begin(cls, layout, weights, v, radius):
        ref = layout.mv(layout.matrix(weights.double()), v.double())
        return cls(layout, v.double(), ref, torch.zeros_like(ref), radius)

    def propose(self, delta):
        q = self.layout.mv(self.layout.matrix(delta.double()), self.v)
        target = self.z + q
        norm = target.norm().item()
        if not isfinite(norm):
            raise ArithmeticError("nonfinite budget proposal")
        if norm <= self.radius:
            return delta
        return delta + self.layout.outer(target * (self.radius / norm - 1), self.v).to(delta)

    def commit(self, actual_weights, atol=1e-6):
        measured = self.layout.mv(self.layout.matrix(actual_weights.double()), self.v) - self.reference
        if not measured.norm() <= self.radius + atol:
            raise ArithmeticError("actual right-direction displacement exceeds budget")
        self.z = measured

    def state_dict(self):
        return {k: getattr(self, k) for k in ("v", "reference", "z", "radius")}
