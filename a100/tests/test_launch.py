import csv
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from a100 import runtime
from a100.site import SOURCE
from a100.train import build, gate


class Integration(unittest.TestCase):
    def test_build(self):
        import runpy

        from omegaconf import OmegaConf

        from a100.site import CONFIG

        root = Path.cwd()
        entry = runpy.run_path(str(root / "source/experiments/qwen3_4b_reproduction/run.py"))
        for phase, kind, stop in (
            ("noop", "vanilla", 152),
            ("smoke", "spectral_soft", 156),
            ("formal", "scalar_matched", 200),
        ):
            cfg, meta = build(root, phase, kind)
            self.assertEqual(meta["stop_step"], stop)
            self.assertEqual(meta["resume_updates"], 2400)
            original = OmegaConf.load(CONFIG)
            self.assertEqual(cfg.actor_rollout_ref.actor, original.actor_rollout_ref.actor)
            self.assertEqual(cfg.data, original.data)
            self.assertEqual(cfg.algorithm, original.algorithm)
            self.assertEqual(cfg.reward, original.reward)
            self.assertEqual(cfg.trainer.total_training_steps, 300)
            self.assertEqual(cfg.trainer.resume_from_path, str(SOURCE))
            if phase == "noop":
                gate(root, meta, [])
                entry["validate_config"](cfg)
            else:
                with self.assertRaises(ValueError):
                    gate(root, meta, [])
        print("DAPO_CONFIG_PASS")

    def test_join(self):
        out = Path.cwd()
        _, meta = build(out, "smoke", "spectral_soft")
        path = out / "test_config.json"
        path.write_text(json.dumps(meta))
        os.environ["DRIFT_FILTER_CONFIG"] = str(path)
        batch = SimpleNamespace(
            batch={"advantages": torch.tensor([[0], [1], [0], [0]]), "response_mask": torch.ones(4, 1)},
            non_tensor_batch={"uid": [1, 1, 2, 2]},
        )
        metrics = {
            "actor/loss": 0.01,
            "actor/entropy": 0.2,
            "critic/rewards/mean": 0.1,
            "response_length/mean": 42,
            "response_length/clip_ratio": 0.3,
        }
        with (out / "updates.jsonl").open("x") as f:
            for i in range(16):
                row = dict(
                    global_optimizer_update=2401 + i, ppo_outer_step=151, optimizer_step_skipped=False
                )
                f.write(json.dumps(row) + "\n")
        runtime.record(151, metrics, batch)
        with (out / "update_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        self.assertEqual(float(rows[0]["nonzero_advantage_group_rate"]), 0.5)
        with self.assertRaises(RuntimeError):
            runtime.record(152, metrics, batch)

    def test_paired(self):
        from unittest.mock import patch

        from a100.compare import compare

        x = {"MATH128": [[0.0, 10.0, 0.0, 1.0]] * 128, "AIME60": [[1.0, 20.0, 0.0, 1.0]] * 60}
        y = {**x, "MATH128": [[0.25, 9.0, 0.0, 1.0]] * 128}
        meta = dict(panel="fixture", implementation="fixture", checkpoint="fixture")
        with patch("a100.compare.read", side_effect=[(meta, x), (meta, y)]):
            result = compare("A", "B")
        self.assertEqual(result["MATH128"]["pass@1"]["paired_95"], [0.25, 0.25])
        self.assertEqual(result["AIME60"]["length"]["delta"], 0.0)
        with patch("a100.compare.read", side_effect=[(meta, x), (dict(meta, panel="other"), y)]):
            with self.assertRaises(ValueError):
                compare("A", "B")
