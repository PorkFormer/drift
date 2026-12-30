"""Read-only verification, usable by the host without torch."""
import json
import math


ARMS = ("cumulative_spectral_soft", "cumulative_spectral_incremental",
        "cumulative_scalar_matched", "cumulative_diagnostic")


def validate_rows(root, meta):
    from math import isclose
    rows = [json.loads(line) for line in (root / "updates.jsonl").read_text().splitlines()]
    kind = meta["rule"]["kind"]
    width = meta["updates_per_step"]
    if not (meta["initial"] and meta["resume_step"] == 150 and meta["resume_updates"] == 2400
            and meta["cumulative"] and len(rows) == meta["actual_updates"]):
        raise ValueError("inconsistent V2 origin")
    for i, row in enumerate(rows):
        t, j = divmod(i, width)
        step = 151 + t
        if not j:
            receipt = json.loads((root / ("behavior_%s.json" % step)).read_text())
            if (receipt != dict(step=step, actual=step-1, published=step-1, updates=2400+i)
                    or row["norm_step_candidate"] != row["norm_cum_candidate"]
                    or row["sigma1_step"] != row["sigma1_cum_before"]):
                raise ValueError("unverified behavior policy")
        if (row["rollout_policy_version"], row["reference_initialization_step"], row["minibatch_index"],
            row["global_optimizer_update"], row["reference_adam_step"]) != (step-1, step, j+1, 2401+i, 2400+i-j):
            raise ValueError("wrong reference lifetime")
        s = row["sigma1_cum_before"]
        budget = math.sqrt(4*row["cumulative_residual_energy"])
        excess = max(0., s-budget)
        delta = .5*excess
        if kind == ARMS[1]:
            delta = .5*min(max(0., row["projection"] or 0.), excess)
            if row["norm_step_actual"] > row["norm_step_candidate"] + row["amplification_tolerance"]:
                raise ValueError("incremental update grew")
        if kind == ARMS[3]:
            delta = 0.
        if not isclose(row["delta"], delta, abs_tol=1e-12) or row["filter_triggered"] != bool(row["delta"]):
            raise ValueError("incorrect cut")
        if not row["filter_triggered"] and row["norm_actual_minus_proposed"] != 0:
            raise ValueError("unexpected correction")
        if kind == ARMS[2] and abs(row["norm_cum_actual"] - row["matched_scale"]*row["norm_cum_candidate"]) > (
                row["write_error_bound"] + 1e-6 * row["norm_cum_candidate"]):
            raise ValueError("cumulative norm match failed")
        for k in ("spectral_estimation_residual", "step_residual", "after_residual"):
            if row[k] is not None and not 0 <= row[k] <= 1e-4:
                raise ValueError("unverified eigensystem")
    return len(rows)
