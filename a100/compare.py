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


def protocol_files(root, meta):
    stage = root / "source"
    manifest = stage / "manifest.sha256"
    if sha(manifest) != meta["implementation"]:
        raise ValueError("changed evaluation manifest")
    files = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    keys = ["a100/evaluate.py", "a100/site.py", "analysis/protocol.lock.json"]
    keys += ["analysis/" + name + ".py" for name in ("panel", "worker", "modules", "protocol", "common", "math_dapo")]
    if not all(sha(stage / k) == files[k] for k in keys):
        raise ValueError("changed inference or scoring code")
    return [files[k] for k in keys]


def compare(left, right, *, v2_stage=None):
    a, x = read(left)
    b, y = read(right)
    if a["panel"] != b["panel"]:
        raise ValueError("incompatible panels")
    if a["implementation"] != b["implementation"] and not (
        v2_stage and {a["implementation"], b["implementation"]} ==
        {v2_stage, "149a010e83ab11f8d97a5e1b8d7b53337f1093858efc2aa7fefd490f481c68a4"}
        and protocol_files(left, a) == protocol_files(right, b)
    ):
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
