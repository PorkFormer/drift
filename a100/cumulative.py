"""V2: compare the FP32 actor with the policy which produced this batch."""
import json
import math

import torch
import torch.distributed as dist

from .filters import FilterFailure, top_one


class Reference:
    """The driver publishes one immutable receipt before entering the actor RPC."""

    def __init__(self, root, width, step, updates):
        self.root, self.width = root, width
        self.completed, self.last = step, updates
        self.weight = None
        self.index = 0

    def begin(self, step, updates, snapshot):
        if step != self.completed + 1 or updates != self.last or self.index >= self.width:
            raise ValueError("invalid actor boundary or Adam counter")
        if self.weight is None:
            receipt = json.loads((self.root / f"behavior_{step}.json").read_text())
            if (receipt["step"], receipt["published"], receipt["actual"], receipt["updates"]) != (
                    step, step-1, step-1, updates) or snapshot.dtype != torch.float32:
                raise ValueError("wrong behavior reference")
            self.version = receipt["actual"]
            self.initial = updates
            self.weight = snapshot  # private clone from Adapter.before
        return self.weight

    def advance(self, count):
        if self.weight is None or count != self.last + 1:
            raise ValueError("missing actual update")
        self.last = count
        self.index += 1
        return dict(minibatch_index=self.index, rollout_policy_version=self.version,
                    reference_initialization_step=self.completed+1, reference_adam_step=self.initial,
                    reference_bytes_local=self.weight.numel()*self.weight.element_size())

    def finish(self, step, updates):
        if step != self.completed + 1 or self.index != self.width or updates != self.last:
            raise ValueError("incomplete PPO step")
        self.completed, self.index, self.weight = step, 0, None


def leading(layout, x, rule, warm, update):
    """Convergence failure uses a verified Gram eigensystem, never a failed direction."""
    try:
        return (*top_one(layout, layout.matrix(x), rule, warm, update), True)
    except FilterFailure:
        from .ppo_spectrum import gram, spectrum
        g = gram(layout, torch.zeros_like(x), x, getattr(layout, "split_rows", []))
        v = x.new_empty(layout.n)
        if g is not None:
            _, right = spectrum(g, None)
            v.copy_(right)
        if layout.group is not None:
            dist.broadcast(v, 0, group=layout.group)
        mat = layout.matrix(x)
        y = layout.mv(mat, v)
        s = y.norm()
        u = y / s
        residual = ((layout.tmv(mat, u) - s*v).norm()/s).item()
        if not residual <= rule.tolerance:
            raise FilterFailure("spectral_nonconvergence", "Gram fallback residual", rule.iterations)
        return s.item(), u, v, residual, rule.iterations, False


@torch.no_grad()
def apply(layout, previous, candidate, ref, rule, warm, update, first):
    """Mutate only candidate, the local optimizer FP32 master shard."""
    step = candidate - previous
    cum = step if first else candidate - ref
    if first and not torch.equal(previous, ref):
        raise ValueError("first step differs from rollout reference")
    ns = layout.norm(step)
    nc = ns if first else layout.norm(cum)
    if not math.isfinite(ns+nc):
        raise ArithmeticError("nonfinite proposal")
    s, tail, proj, iters, error, converged = 0., 0., None, 0, None, None
    v = warm
    if nc:
        s, u, v, error, iters, converged = leading(layout, cum, rule, warm, update)
        proj = torch.dot(u, layout.mv(layout.matrix(step), v)).item()
        tail = max(0., nc**2 - s**2)
        if s > math.sqrt(.95)*nc:
            tail = layout.norm(torch.add(cum, layout.outer(u, v), alpha=-s))**2
    budget = math.sqrt(rule.tau/(1-rule.tau) * tail)
    excess = max(0., s-budget)
    cut = rule.alpha * excess
    if rule.kind == "cumulative_spectral_incremental":
        cut = rule.alpha * min(max(proj or 0., 0.), excess)
    if rule.kind == "cumulative_diagnostic" or not rule.enabled:
        cut = 0.
    ss, step_ok, step_error, step_iters = s, converged, error, iters
    if not first:
        ss, step_ok, step_error, step_iters = 0., None, None, 0
        if ns:
            ss, _, _, step_error, step_iters, step_ok = leading(layout, step, rule, None, update)
    distance, scale, correction, reduction = 0., 1., 0., 0.
    if cut:
        # Both counterfactuals use this same U_cum. Match the norm of V2-A.
        spectral = layout.outer(u, v).mul_(-cut)
        scale = layout.norm(cum + spectral) / nc
        scalar = cum * (scale-1)
        distance = layout.norm(spectral - scalar)
        change = scalar if rule.kind == "cumulative_scalar_matched" else spectral
        reduction = s*(1-scale) if change is scalar else cut
        correction = layout.norm(change)
        accepted = step + change
        candidate.add_(change)
        del scalar, spectral, change
    else:
        accepted = step
    actual = candidate - previous
    na = layout.norm(actual)
    write_error = layout.norm(actual - accepted)
    bound = torch.finfo(candidate.dtype).eps * layout.norm(candidate)
    if not write_error <= bound:
        raise ArithmeticError("excessive V2 write error")
    tolerance = write_error + 1e-6*ns
    if rule.kind == "cumulative_spectral_incremental" and na > ns + tolerance:
        raise ArithmeticError("incremental step amplified")
    after, sa, after_ok, after_error, after_iters = nc, s, converged, error, iters
    if cut:
        written = candidate - ref
        after = layout.norm(written)
        sa, after_ok, after_error, after_iters = 0., None, None, 0
        if after:
            sa, _, _, after_error, after_iters, after_ok = leading(layout, written, rule, v, update)
    rho = (s/nc)**2 if nc else None
    ra = (sa/after)**2 if after else None
    diff = layout.norm(actual-step)
    info = dict(
        status="filtered" if cut else ("diagnostic" if rule.kind == "cumulative_diagnostic" else "no_trigger"),
        spectrum_scope="rollout_cumulative", filter_triggered=bool(cut), spectral_estimation_valid=bool(nc),
        spectral_nonconvergence=any(ok is False for ok in (converged, step_ok, after_ok)),
        power_converged=converged, power_iterations=iters, spectral_estimation_residual=error,
        step_power_converged=step_ok, step_iterations=step_iters, step_residual=step_error,
        after_power_converged=after_ok, after_iterations=after_iters, after_residual=after_error,
        norm_step_candidate=ns, norm_step_actual=na, norm_cum_candidate=nc, norm_cum_actual=after,
        sigma1_step=ss, sigma1_cum_before=s, sigma1_cum_after=sa, rho_step=(ss/ns)**2 if ns else None,
        rho_cum_before=rho, rho_cum_after=ra, cumulative_residual_energy=tail,
        projection=proj, normalized_projection=proj/ns if ns and nc else None,
        spectral_budget=budget, excess=excess, delta=cut, matched_scale=scale,
        correction_norm=correction, write_error_fro=write_error, write_error_bound=bound,
        step_amplified=na > ns, step_amplification=na/ns if ns else None, amplification_tolerance=tolerance,
        norm_fro_proposed=ns, norm_fro_filtered=layout.norm(accepted), norm_fro_actual=na,
        norm_actual_minus_proposed=diff, norm_spectral_minus_scalar=distance,
        reduction_sigma1=reduction, reduction_fraction=reduction/s if s else 0.,
        sigma1_proposed=s, E1_proposed=s*s, Erest_proposed=tail, rho_proposed=rho,
        sigma1_filtered=sa, rho_filtered=ra)
    return info, v
