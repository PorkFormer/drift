"""Paired question bootstrap of any two completed evaluation directories."""

import argparse
import json
from pathlib import Path

import numpy as np

from .site import sha


def read(folder):
    meta = json.loads((folder / "evaluation.json").read_text())
    receipt = folder / "weights.json"
    if sha(receipt) != meta["weights"]:
        raise ValueError("weights receipt changed")
    source = json.loads(receipt.read_text())
    if any(meta[key] != source[key] for key in ("checkpoint", "hf")):
        raise ValueError("evaluation source mismatch")
    panel = folder / "panel.json"
    if sha(panel) != meta["panel"]:
        raise ValueError("panel changed")
    sets = {"MATH128": [], "AIME60": []}
    for p in json.loads(panel.read_text()):
        rows = []
        for seed in p["seeds"]:
            q = p["question_id"]
            file = folder / f"generations/checkpoint/{q}_{seed}.json"
            r = json.loads(file.read_text())
            if (r["dataset"], r["question_id"], r["seed"]) != (p["dataset"], q, seed):
                raise ValueError(file)
            rows.append([r["correct"], r["length"], r["cap"], not r["invalid"]])
        if len(rows) != 4:
            raise ValueError("expected four samples")
        sets["MATH128" if p["dataset"] == "MATH500" else "AIME60"].append(np.mean(rows, axis=0))
    if [len(q) for q in sets.values()] != [128, 60]:
        raise ValueError("incomplete panels")
    return meta, sets


def compare(left, right):
    a, x = read(left)
    b, y = read(right)
    if any(a[k] != b[k] for k in ("panel", "implementation")):
        raise ValueError("incompatible evaluations")
    result = dict(baseline=a["checkpoint"], treatment=b["checkpoint"], draws=10000, seed=42)
    rng = np.random.default_rng(42)
    for panel, rows in x.items():
        n = len(rows)
        draws = rng.integers(0, n, size=(10000, n))
        result[panel] = {}
        for k, u, v in zip(
            ("pass@1", "length", "truncation", "valid"),
            np.array(rows).T,
            np.array(y[panel]).T,
            strict=True,
        ):
            change = v - u
            result[panel][k] = dict(
                baseline=u.mean(),
                treatment=v.mean(),
                delta=change.mean(),
                paired_95=np.quantile(change[draws].mean(1), [0.025, 0.975]).tolist(),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("treatment", type=Path)
    args = parser.parse_args()
    Path("comparison.json").write_text(json.dumps(compare(args.baseline, args.treatment), indent=2))
