"""Small-matrix NumPy reference for optimizer-independent update filters.

This file is for mathematical alignment and small deterministic checks. It is
NOT an A100/verl/FSDP adapter, and its full NumPy SVD is NOT an implementation proposal for
the embedding/head of a 4B model.

U always means the COMPLETE proposed increment from the original optimizer,
including weight decay when that optimizer applies it. None of these functions
reads or changes AdamW moments or any other optimizer state. A production wrapper
must apply the accepted increment to the actual authoritative parameter storage
and synchronize that accepted parameter value to rollout workers.

Matrices use logical shape [output/vocabulary, input/hidden]. Shared embedding
and head weights are one parameter, not two filtering targets. Computation here
uses float64. Production partitioning, master weights, rounding, tied storage,
and checkpoint restoration are deliberately outside this reference.

Run: python update_filters_reference.py
This writes reference_validation.json next to this file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _matrix(value: np.ndarray, name: str = "U") -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _nonnegative_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def spectral_filter(
    U: np.ndarray,
    tau: float = 0.8,
    alpha: float = 0.5,
    sigma_floor: float = 0.0,
    *,
    enabled: bool = True,
) -> np.ndarray:
    """Reduce only the exact first singular component of a small matrix.

    E_rest = sum(sigma_i**2 for i >= 2)
    cap = max(sigma_floor, sqrt(tau / (1 - tau) * E_rest))
    sigma_new = sigma_1 - alpha * max(sigma_1 - cap, 0)

    enabled=False or alpha=0 returns the original numerical values without an
    SVD. Inputs are never modified. With 0<alpha<1, the top-1 energy ratio need
    not fall below tau. A positive floor can also prevent reaching tau.

    For alpha=1, sigma_floor=0 and tau>=0.5, the exact result has top-1 energy
    ratio <= tau, unless it is the zero matrix (ratio then undefined). If tau is
    below 0.5, the former first singular value can fall below sigma_2; do not
    infer a bound on the new largest singular value from the clipped coefficient.
    """
    U = _matrix(U)
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not enabled or alpha == 0.0:
        return U.copy()

    tau = float(tau)
    if not np.isfinite(tau) or not 0.0 < tau < 1.0:
        raise ValueError("tau must be in (0, 1)")
    sigma_floor = _nonnegative_scalar(sigma_floor, "sigma_floor")
    left, singular, right_t = np.linalg.svd(U, full_matrices=False)
    # Sum the tail directly, avoiding cancellation in ||U||_F^2 - sigma_1^2.
    tail_energy = float(np.dot(singular[1:], singular[1:]))
    cap = max(sigma_floor, float(np.sqrt(tau / (1.0 - tau) * tail_energy)))
    reduction = alpha * max(float(singular[0]) - cap, 0.0)
    if reduction == 0.0:
        return U.copy()
    return U - reduction * np.outer(left[:, 0], right_t[0, :])


def frobenius_cap(U: np.ndarray, radius: float) -> np.ndarray:
    """Euclidean projection of the full candidate matrix onto a Frobenius ball."""
    U = _matrix(U)
    radius = _nonnegative_scalar(radius, "radius")
    norm = float(np.linalg.norm(U, ord="fro"))
    if norm <= radius:
        return U.copy()
    return U * (radius / norm)


def norm_matched_scalar(U: np.ndarray, target_filtered: np.ndarray) -> np.ndarray:
    """Uniformly scale U to match the Frobenius norm of a filtered candidate.

    This is a geometry control, not a separate spectral filter. When the target
    is a contraction of U, the scale is <=1. If U is zero, a nonzero target
    cannot be matched by scalar multiplication and is rejected.
    """
    U = _matrix(U)
    target = _matrix(target_filtered, "target_filtered")
    if target.shape != U.shape:
        raise ValueError("target_filtered must have the same shape as U")
    raw_norm = float(np.linalg.norm(U, ord="fro"))
    target_norm = float(np.linalg.norm(target, ord="fro"))
    if raw_norm == 0.0:
        if target_norm != 0.0:
            raise ValueError("a zero U cannot be scaled to a nonzero target norm")
        return U.copy()
    if target_norm == raw_norm:
        return U.copy()
    return U * (target_norm / raw_norm)


def uniform_scale(U: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    """Low-cost diagnostic: uniformly scale all E/H candidate increments.

    This needs no singular-vector estimation. It is NOT equivalent to
    norm_matched_scalar across divergent on-policy training runs.
    """
    U = _matrix(U)
    fraction = float(fraction)
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be finite and in [0, 1]")
    if fraction == 1.0:
        return U.copy()
    return fraction * U


def right_subspace_budget(
    U: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    budget: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the cumulative action on one FIXED right direction into a ball.

    Preconditions:
      * v is a unit vector in the input/hidden dimension of the GLOBAL logical W.
      * z = (W_current - W_ref) @ v, with a fixed reference W_ref and fixed v.
      * budget is a cumulative displacement radius, not a single-update bound.

    q = U @ v
    z_next = projection_ball(z + q, budget)
    U_filtered = U + outer(z_next - z - q, v)

    This is the exact Frobenius-nearest candidate satisfying
    ||z + U_filtered @ v||_2 <= budget. It preserves U @ (I - v v^T), and the
    correction has rank at most one. Left/output directions may change freely.

    Never silently renormalize or replace v while keeping the old z. Persist v,
    z and the reference semantics across a resume. In exact arithmetic, the
    returned state equals z + U_filtered @ v. Production code must account for
    parameter rounding and update the state from the increment actually applied.
    """
    U = _matrix(U)
    v_raw, z_raw = np.asarray(v), np.asarray(z)
    if np.iscomplexobj(v_raw) or np.iscomplexobj(z_raw):
        raise ValueError("v and z must be real")
    v = np.asarray(v_raw, dtype=np.float64)
    z = np.asarray(z_raw, dtype=np.float64)
    if v.ndim != 1 or v.shape[0] != U.shape[1]:
        raise ValueError("v must have one entry per input/hidden dimension")
    if z.ndim != 1 or z.shape[0] != U.shape[0]:
        raise ValueError("z must have one entry per output/vocabulary dimension")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(z)):
        raise ValueError("v and z must contain only finite values")
    if not np.isclose(np.linalg.norm(v), 1.0, rtol=1e-12, atol=1e-12):
        raise ValueError("v must already be unit length; z depends on its basis")
    budget = _nonnegative_scalar(budget, "budget")
    q = U @ v
    proposed_z = z + q
    proposed_norm = float(np.linalg.norm(proposed_z))
    if proposed_norm <= budget:
        # Avoid a numerical correction when the constraint is inactive.
        return U.copy(), proposed_z.copy()
    next_z = proposed_z * (budget / proposed_norm)
    filtered = U + np.outer(next_z - proposed_z, v)
    return filtered, next_z


def self_check() -> dict:
    """Deterministic small checks of the mathematical properties and caveats."""
    rng = np.random.default_rng(20261217)
    tolerance = 2e-12
    checks = []

    # A rotated rectangular matrix catches accidental elementwise filtering.
    left = np.linalg.qr(rng.normal(size=(9, 6)), mode="reduced")[0]
    right = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    singular = np.array([12.0, 3.0, 2.0, 1.0, 0.5, 0.1])
    U = (left * singular) @ right.T
    original = U.copy()
    filtered = spectral_filter(U, tau=0.6, alpha=0.5)
    P = np.outer(left[:, 0], right[:, 0])
    cap = np.sqrt(0.6 / 0.4 * np.sum(singular[1:] ** 2))
    accepted_sigma = singular[0] - 0.5 * (singular[0] - cap)
    residual_error = float(
        np.linalg.norm((filtered - accepted_sigma * P) - (U - singular[0] * P))
    )
    assert residual_error < tolerance
    assert np.array_equal(U, original)
    checks.append({"name": "rotated_tail_preserved", "passed": True,
                   "residual_error_fro": residual_error})

    def top_ratio(matrix: np.ndarray) -> float:
        s = np.linalg.svd(matrix, compute_uv=False)
        energy = float(np.dot(s, s))
        return float(s[0] ** 2 / energy) if energy > 0.0 else 0.0

    concentrated = np.diag([10.0, 1.0, 0.5])
    raw_ratio = top_ratio(concentrated)
    soft_ratio = top_ratio(spectral_filter(concentrated, tau=0.8, alpha=0.5))
    hard_ratio = top_ratio(spectral_filter(concentrated, tau=0.8, alpha=1.0))
    assert 0.8 < soft_ratio < raw_ratio
    assert hard_ratio <= 0.8 + tolerance
    checks.append({"name": "soft_clip_does_not_guarantee_ratio_bound", "passed": True,
                   "target_tau": 0.8, "raw_ratio": raw_ratio,
                   "soft_ratio": soft_ratio, "hard_ratio": hard_ratio})

    pure = np.diag([5.0, 0.0, 0.0])
    no_floor = spectral_filter(pure, alpha=1.0, sigma_floor=0.0)
    with_floor = spectral_filter(pure, alpha=1.0, sigma_floor=0.75)
    assert np.array_equal(no_floor, np.zeros_like(pure))
    assert np.array_equal(with_floor, np.diag([0.75, 0.0, 0.0]))
    assert top_ratio(with_floor) == 1.0  # A floor can intentionally prevent tau.
    checks.append({"name": "pure_rank_one_floor_behavior", "passed": True,
                   "hard_no_floor_norm": float(np.linalg.norm(no_floor)),
                   "hard_with_floor_norm": float(np.linalg.norm(with_floor)),
                   "with_floor_top_ratio": top_ratio(with_floor)})

    matched = norm_matched_scalar(U, filtered)
    norm_error = abs(float(np.linalg.norm(matched) - np.linalg.norm(filtered)))
    scale = float(np.linalg.norm(filtered) / np.linalg.norm(U))
    assert norm_error < tolerance
    assert np.allclose(matched, scale * U, rtol=0.0, atol=tolerance)
    capped = frobenius_cap(U, radius=2.0)
    assert abs(float(np.linalg.norm(capped)) - 2.0) < tolerance
    checks.append({"name": "matched_norm_and_frobenius_cap", "passed": True,
                   "matched_norm_error": norm_error,
                   "uniform_scale": scale, "capped_norm": float(np.linalg.norm(capped))})

    half = uniform_scale(U, 0.5)
    assert np.allclose(half, 0.5 * U, rtol=0.0, atol=tolerance)
    assert abs(float(np.linalg.norm(half, "fro") / np.linalg.norm(U, "fro")) - 0.5) < tolerance
    assert np.array_equal(uniform_scale(U, 1.0), U)
    checks.append({"name": "cheap_uniform_half_diagnostic", "passed": True,
                   "scale": 0.5, "norm_ratio": float(np.linalg.norm(half) / np.linalg.norm(U))})

    v = rng.normal(size=6)
    v /= np.linalg.norm(v)
    orthogonal = np.eye(6) - np.outer(v, v)
    z = np.zeros(9)
    displacement = np.zeros((9, 6))
    budget = 0.7
    max_state_norm = 0.0
    max_orthogonal_error = 0.0
    max_state_error = 0.0
    for _ in range(12):
        # The left vector changes every step; only the right vector stays fixed.
        candidate = 0.2 * rng.normal(size=(9, 6)) + np.outer(rng.normal(size=9), v)
        accepted, next_z = right_subspace_budget(candidate, v, z, budget)
        max_state_error = max(max_state_error, float(np.linalg.norm(z + accepted @ v - next_z)))
        max_orthogonal_error = max(
            max_orthogonal_error,
            float(np.linalg.norm((accepted - candidate) @ orthogonal)),
        )
        displacement += accepted
        max_state_error = max(max_state_error, float(np.linalg.norm(displacement @ v - next_z)))
        max_state_norm = max(max_state_norm, float(np.linalg.norm(next_z)))
        z = next_z
    assert max_state_norm <= budget + tolerance
    assert max_orthogonal_error < tolerance
    assert max_state_error < tolerance
    checks.append({"name": "fixed_right_direction_cumulative_bound", "passed": True,
                   "steps": 12, "budget": budget, "max_state_norm": max_state_norm,
                   "max_orthogonal_error_fro": max_orthogonal_error,
                   "max_state_consistency_error": max_state_error})

    identity = np.eye(3)
    assert np.array_equal(spectral_filter(U, enabled=False), U)
    assert np.array_equal(spectral_filter(U, alpha=0.0), U)
    assert np.array_equal(spectral_filter(identity), identity)
    assert np.array_equal(frobenius_cap(U, float(np.linalg.norm(U)) + 1.0), U)
    assert np.array_equal(norm_matched_scalar(U, U), U)
    small_candidate = 0.01 * U
    inactive, next_z = right_subspace_budget(small_candidate, v, np.zeros(9), budget=10.0)
    assert np.array_equal(inactive, small_candidate)
    assert np.array_equal(next_z, small_candidate @ v)
    checks.append({"name": "disabled_and_inactive_filters_are_identity", "passed": True})

    return {
        "purpose": "Small-matrix mathematical reference; not an A100/FSDP training result",
        "numpy_version": np.__version__,
        "dtype": "float64",
        "seed": 20261217,
        "absolute_tolerance": tolerance,
        "passed": True,
        "checks": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-json", type=Path,
        default=Path(__file__).resolve().with_name("reference_validation.json"),
    )
    args = parser.parse_args()
    result = self_check()
    args.validation_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "checks": len(result["checks"]),
                      "validation_file": str(args.validation_json.resolve())}, ensure_ascii=False))
