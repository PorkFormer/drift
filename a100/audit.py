"""Summarize one run's rank-zero update attempts, including failures and skips."""

import json
from collections import Counter

import numpy as np


def summarize(root):
    rows = []
    for name in ("updates", "failure"):
        path = root / f"{name}.jsonl"
        if path.exists():
            rows.extend(map(json.loads, path.read_text().splitlines()))
    statuses = Counter(row["status"] for row in rows)
    accepted = [r for r in rows if "norm_fro_actual" in r]
    estimates = [r for r in accepted if r.get("spectral_estimation_valid")]
    triggers = sum(r["filter_triggered"] for r in accepted)
    summary = dict(
        scope="rank0_single_optimizer_update",
        attempts=len(rows),
        accepted=len(accepted),
        statuses=statuses,
        skips=statuses["skipped"],
        valid_estimates=len(estimates),
        triggers=triggers,
        trigger_rate=triggers / len(accepted) if accepted else None,
    )
    if accepted and "step_amplified" in accepted[0]:
        n = sum(r["step_amplified"] for r in accepted)
        summary.update(scope="rollout_cumulative", amplified=n, amplified_rate=n/len(accepted),
                       amplified_from_zero=sum(r["step_amplified"] and not r["norm_step_candidate"] for r in accepted))
    for key in (
        "step_amplification",
        "power_iterations",
        "spectral_estimation_residual",
        "filter_ms",
        "update_walltime_ms",
        "collectives",
        "collective_ms",
        "collective_bytes",
        "peak_gpu_memory_mib",
        "write_error_fro",
        "reduction_sigma1",
        "reduction_fraction",
    ):
        values = [
            r[key] for r in rows if r.get(key) is not None and (key != "power_iterations" or r[key] > 0)
        ]
        if values:
            p50, p95 = np.percentile(values, [50, 95])
            summary[key] = dict(n=len(values), p50=float(p50), p95=float(p95), max=max(values))
    (root / "update_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
