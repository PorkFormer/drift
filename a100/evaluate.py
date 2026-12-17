"""Offline only. Reuse drift's frozen panel, BF16 model checks, seeds and verifier."""

import argparse
import json
import os
import runpy
import tempfile
from pathlib import Path

from .site import RLVR, SOURCE, sha


def panel(checkpoint, out):
    import yaml

    inputs = {"MATH500": str(RLVR / "data/math500/math-500-verl.parquet")}
    for year in (2024, 2025):
        inputs[f"AIME{year}"] = str(RLVR / f"data/rlvr/aime-{year}-verl.parquet")

    def hf(path):
        return dict(
            step=int(path.name.removeprefix("global_step_")), path=str(path / "actor/huggingface")
        )

    cfg = dict(
        output=str(out), datasets=inputs, checkpoints=dict(P=hf(SOURCE), G=hf(SOURCE), D=hf(checkpoint))
    )
    path = out / "panel.yaml"
    path.write_text(yaml.safe_dump(cfg))
    os.environ["DRIFT_CONFIG"] = str(path)
    runpy.run_module("panel", run_name="__main__")
    rows = json.loads((out / "panel.json").read_text())
    if len(rows) != 188 or any(len(r["seeds"]) != 4 for r in rows):
        raise ValueError("wrong evaluation protocol")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    checkpoint = parser.parse_args().checkpoint.resolve()
    out = Path.cwd()
    panel(checkpoint, out)
    from worker import run

    with tempfile.TemporaryDirectory(prefix="weights-", dir=out) as tmp:
        run("checkpoint", Path(tmp), False, tied_output=True, select=lambda condition, key: "D")
    (out / "evaluation.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(checkpoint),
                panel=sha(out / "panel.json"),
                implementation=sha(out / "source/manifest.sha256"),
            )
        )
    )


if __name__ == "__main__":
    main()
