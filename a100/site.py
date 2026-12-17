"""Immutable inputs for the December HPC4 reproduction."""

import hashlib
import os
from pathlib import Path

ROOT = Path(os.getenv("DRIFT_ROOT", Path(__file__).resolve().parents[1]))
RLVR = ROOT.parent
TREE = RLVR / "h100-training-plots"
COMMIT = "b3758a2e6023c3ecadfdf8c628dae94121920b18"
FIRST = RLVR / "experiments/qwen3_4b_vanilla_dapo_8k_gsn1_s300"
RUN = FIRST.with_name(FIRST.name + "_g256_from100")
SOURCE = RUN / "checkpoints/global_step_150"
CONFIG = RUN / "job-4037340-ULqW6x/resolved.yaml"
TRAIN_SHA = "8f924121265c7939514f46ada156d33ca0b31db58fd2bd418dd0a03381b907de"
CONFIG_SHA = "c0a144649a6accc628abd06d36f283bf1d1e5d4dc7aa973457ef543fa281e32f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
