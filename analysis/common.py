import csv
import json
import os
from pathlib import Path

import yaml

config_path = Path(os.environ.get("DRIFT_CONFIG", "experiment_config.yaml")).resolve()
spec = yaml.safe_load(config_path.read_text())


def resolve(value):
    return (config_path.parent / Path(value).expanduser()).resolve()


HERE = resolve(spec["output"])
HERE.mkdir(parents=True, exist_ok=True)
paths = {k: resolve(spec["checkpoints"][k]["path"]) for k in "PGD"}
cfg = dict(
    panel_seed=42,
    samples=4,
    horizon=8192,
    bootstrap_seed=42,
    bootstrap_draws=10000,
    checkpoints={},
)
for k, p in paths.items():
    architecture = json.loads((p / "config.json").read_text())
    if architecture["model_type"] != "qwen3" or not architecture["tie_word_embeddings"]:
        raise ValueError("This replication targets tied Qwen3 checkpoints")
    cfg["checkpoints"][k] = dict(
        step=spec["checkpoints"][k]["step"],
        layers=architecture["num_hidden_layers"],
        tied=True,
        path=str(p),
    )


def band(index):
    return ("Early", "Middle", "Late")[3 * index // cfg["checkpoints"]["G"]["layers"]]


def table(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tensors(path, stack):
    from safetensors import safe_open

    result = {}
    for file in path.glob("*.safetensors"):
        h = stack.enter_context(safe_open(str(file), framework="pt"))
        for key in h.keys():
            assert key not in result
            result[key] = h
    return result
