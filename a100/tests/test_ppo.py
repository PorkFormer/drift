import json
import tempfile
import unittest
from pathlib import Path

import torch

from a100.filters import Slice
from a100.ppo_spectrum import StepSpectrum, verify_steps


class TestPPO(unittest.TestCase):
    def test_resume_and_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observer = StepSpectrum(Slice(0, 6, (3, 2)), [], root, 2, 156, 2496)
            w = torch.zeros(6)
            for i, delta in enumerate(([4, 0], [-4, 0], [2, 0], [3, 0], [0, 1], [0, 2])):
                old = w.clone()
                w[:2] += torch.tensor(delta)
                observer.observe(dict(ppo_outer_step=157+i//2, global_optimizer_update=2497+i,
                                      norm_fro_actual=(w-old).norm().item()), old, w)
            meta = dict(resume_step=156, stop_step=159, resume_updates=2496, updates_per_step=2, shape=(3, 2))
            self.assertEqual(verify_steps(root, meta), 3)
            first, second, third = map(json.loads, (root / "ppo_spectrum.jsonl").read_text().splitlines())
            self.assertIsNone(first["ppo_rho"])
            self.assertEqual(first["ppo_coherence"], -1)
            self.assertIsNone(second["ppo_right_cosine"])
            self.assertEqual(second["ppo_coherence"], 1)
            self.assertEqual(second["ppo_E1"], 25)
            self.assertEqual(third["ppo_right_cosine"], 0)
            with self.assertRaises(ValueError):
                verify_steps(root, dict(meta, stop_step=160))
            with self.assertRaises(RuntimeError):
                observer.observe(dict(ppo_outer_step=160, global_optimizer_update=2504), w, w)
