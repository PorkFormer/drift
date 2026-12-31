import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from a100.cumulative import Reference, apply
from a100.filters import Rule, Slice, filter_update, V2
from a100.runtime import actor_boundary

A, B, CONTROL, DIAG = V2


def diag(a, b):
    return torch.diag(torch.tensor([a, b], dtype=torch.float32)).flatten()


class Cumulative(unittest.TestCase):
    def run_one(self, mode, prev, delta, first=False, **kw):
        candidate = prev + delta
        r, _ = apply(Slice(0, 4, (2, 2)), prev, candidate, diag(0, 0), Rule(mode, **kw), None, 1, first)
        return candidate, r

    def test_first_equivalence(self):
        x = diag(5, 1)
        v1, _, _ = filter_update(Slice(0, 4, (2, 2)), x, Rule("spectral_soft"), update=1)
        actual, r = self.run_one(A, diag(0, 0), x, True)
        torch.testing.assert_close(actual, v1)
        self.assertEqual(r["sigma1_step"], r["sigma1_cum_before"])
        self.assertEqual(r["norm_step_candidate"], r["norm_cum_candidate"])
        self.assertTrue(r["filter_triggered"])
        with self.assertRaises(ValueError):
            self.run_one(A, diag(1, 0), x, True)

    def test_buildup_actual_history(self):
        prev = diag(0, 0)
        for i, sign in enumerate((1, -1, 1)):
            prev, row = self.run_one(A, prev, diag(.01, sign*.008), not i)
            self.assertLess(row["rho_step"], .8)
            if i == 1:
                self.assertTrue(row["filter_triggered"])
                self.assertAlmostEqual(prev[0].item(), .01, places=6)
            if i == 2:
                self.assertAlmostEqual(row["sigma1_cum_before"], .02, places=6)

    def test_corrective_and_amplification(self):
        prev, delta = diag(10, 0), diag(-1, 0)
        actual, r = self.run_one(B, prev, delta)
        self.assertLess(r["projection"], 0)
        self.assertFalse(r["step_amplified"])
        self.assertTrue(torch.equal(actual, prev + delta))
        _, r = self.run_one(A, prev, delta)
        self.assertTrue(r["step_amplified"])
        self.assertAlmostEqual(r["step_amplification"], 5.5)
        _, r = self.run_one(B, prev, -delta)
        self.assertAlmostEqual(r["delta"], .5)
        self.assertLess(r["norm_step_actual"], r["norm_step_candidate"])

    def test_scalar_and_fallback(self):
        prev, delta = diag(3, 0), diag(1, 1)
        a, r = self.run_one(A, prev, delta, iterations=1)
        self.assertFalse(r["power_converged"])
        b, q = self.run_one(CONTROL, prev, delta, iterations=1)
        self.assertAlmostEqual(r["norm_cum_actual"], q["norm_cum_actual"], places=6)
        self.assertAlmostEqual((a-b).norm().item(), q["norm_spectral_minus_scalar"], places=6)
        self.assertGreater(q["norm_spectral_minus_scalar"], 0)
        for mode in V2:
            x, z = self.run_one(mode, prev, -prev)
            self.assertFalse(z["filter_triggered"])
            self.assertFalse(x.any())

    def test_driver_and_receipts(self):
        from a100.v2_audit import validate_rows
        from a100.runtime import record
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            for mode in V2:
                root = Path(tmp) / mode
                root.mkdir()
                cfg = dict(cumulative=True, output=str(root), resume_step=150, stop_step=151,
                           resume_updates=2400, updates_per_step=2, run_id=mode, source_checkpoint_step=150,
                           checkpoint_stage="pre_anomaly", resume_integrity="partial_resume",
                           initial=True, actual_updates=2, rule={"kind": mode})
                trainer = SimpleNamespace(global_steps=151, _rollout_policy_version=150,
                                          _validate_rollout_policy_version=lambda batch: 150)
                ref = Reference(root, 2, 150, 2400)
                batch = SimpleNamespace(batch={"advantages": torch.ones(2, 1), "response_mask": torch.ones(2, 1)},
                                        non_tensor_batch={"uid": [1, 1]})
                metrics = {"actor/loss": .01, "actor/entropy": .7, "critic/rewards/mean": .1,
                           "response_length/mean": 2200, "response_length/clip_ratio": .15,
                           "training/rollout_policy_version": 150}
                with patch("a100.runtime.config", return_value=cfg):
                    actor_boundary(trainer, batch)
                    prev = diag(0, 0)
                    with (root/"updates.jsonl").open("w") as f:
                        for i in range(2):
                            ref.begin(151, 2400+i, prev)
                            prev, row = self.run_one(mode, prev, diag(5, 1), not i)
                            row.update(ref.advance(2401+i), ppo_outer_step=151,
                                       global_optimizer_update=2401+i, optimizer_step_skipped=False)
                            f.write(json.dumps(row)+"\n")
                    record(151, metrics, batch)
                    with (root/"update_metrics.csv").open() as f:
                        self.assertEqual([r["minibatch_index"] for r in csv.DictReader(f)], ["1", "2"])
                    self.assertEqual(validate_rows(root, cfg), 2)
                    (root/"behavior_151.json").write_text("{}")
                    with self.assertRaises(ValueError):
                        validate_rows(root, cfg)

    def test_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(cumulative=True, output=tmp, resume_step=150, stop_step=152,
                       resume_updates=2400, updates_per_step=2)
            trainer = SimpleNamespace(global_steps=151, _rollout_policy_version=150,
                                      _validate_rollout_policy_version=lambda batch: batch)
            ref = Reference(Path(tmp), 2, 150, 2400)
            with patch("a100.runtime.config", return_value=cfg):
                with self.assertRaises(ValueError):
                    actor_boundary(trainer, 149)
                for step in (151, 152):
                    trainer.global_steps, trainer._rollout_policy_version = step, step-1
                    actor_boundary(trainer, step-1)
                    start = diag(step, 1)
                    for i in (1, 2):
                        w = ref.begin(step, ref.last, start if i == 1 else diag(0, 0))
                        self.assertIs(w, start)
                        self.assertEqual(ref.advance(ref.last+1)["minibatch_index"], i)
                        if i == 1:
                            with self.assertRaises(ValueError):
                                ref.finish(step, ref.last)
                    ref.finish(step, ref.last)
                    self.assertIsNone(ref.weight)
