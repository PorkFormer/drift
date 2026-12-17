import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from a100.audit import summarize
from a100.restore import check_extra, check_moments, cursor, first_batch
from a100.site import SOURCE
from a100.train import build, gate


class Audit(unittest.TestCase):
    def test_moments_and_extra(self):
        p = torch.nn.Parameter(torch.ones(4))
        optimizer = torch.optim.AdamW([p])
        p.grad = torch.ones_like(p)
        optimizer.step()
        saved = copy.deepcopy(optimizer.state_dict())
        check_moments(optimizer, saved)
        saved["state"][0]["exp_avg"][0] += 1
        with self.assertRaises(ValueError):
            check_moments(optimizer, saved)
        rng = {"cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "random": random.getstate()}
        schedule = {"last_epoch": 150}
        extra = {"lr_scheduler": schedule, "rng": rng}
        check_extra(extra, copy.deepcopy(rng), schedule)
        for bad in (dict(rng, cpu=torch.zeros_like(rng["cpu"])), dict(rng, random=None)):
            with self.assertRaises(ValueError):
                check_extra(extra, bad, schedule)
        with self.assertRaises(ValueError):
            check_extra(extra, rng, {"last_epoch": 149})

    def test_real_cursor(self):
        from torchdata.stateful_dataloader import StatefulDataLoader
        from torchdata.stateful_dataloader.sampler import RandomSampler

        state = torch.load(SOURCE / "data.pt", map_location="cpu", weights_only=False)
        self.assertEqual(cursor(state), 109056)
        indices = range(1790900)
        loader = StatefulDataLoader(
            indices,
            sampler=RandomSampler(indices, generator=torch.Generator()),
            batch_size=256,
            num_workers=8,
            drop_last=True,
        )
        loader.load_state_dict(state)
        iterator = iter(loader)
        batch = next(iterator)
        cfg = dict(resume_source=str(SOURCE), initial=True, output=str(Path.cwd()))
        first_batch(loader, cfg, len(batch))
        self.assertEqual(cursor(loader.state_dict()), 109312)
        with self.assertRaises(ValueError):
            first_batch(loader, cfg, len(batch) - 1)
        print("S150_LOADER_PASS", len(batch), cursor(loader.state_dict()))

    def test_summary(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            rows = [
                dict(status="skipped"),
                dict(
                    status="spectral_nonconvergence",
                    filter_triggered=False,
                    norm_fro_actual=1,
                    filter_ms=1,
                    spectral_estimation_valid=False,
                    power_iterations=64,
                ),
                dict(
                    status="filtered",
                    filter_triggered=True,
                    norm_fro_actual=0.7,
                    filter_ms=3,
                    spectral_estimation_valid=True,
                    power_iterations=4,
                ),
            ]
            (out / "updates.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (out / "failure.jsonl").write_text(json.dumps(dict(status="nonfinite_proposal")))
            summary = summarize(out)
            self.assertEqual(summary["skips"], 1)
            self.assertEqual(summary["valid_estimates"], 1)
            self.assertEqual(summary["trigger_rate"], 0.5)
            self.assertEqual(summary["filter_ms"]["p50"], 2.0)
            self.assertAlmostEqual(summary["filter_ms"]["p95"], 2.9)
            self.assertEqual(summary["statuses"]["nonfinite_proposal"], 1)

    def test_stage_protocol(self):
        root = Path.cwd()
        for stop in (200, 250, 300):
            for arm in ("vanilla", "spectral_soft", "scalar_matched"):
                cfg, meta = build(root, "formal", arm, until=stop)
                self.assertEqual(cfg.trainer.total_training_steps, 300)
                self.assertEqual(cfg.actor_rollout_ref.actor.optim.total_training_steps, 300)
                self.assertEqual(meta["stop_step"], stop)
                self.assertEqual(meta["resume_integrity"], "partial_resume")
                self.assertEqual(meta["resume_updates"], 2400)
        for phase in ("noop", "smoke", "restore"):
            with self.assertRaises(ValueError):
                build(root, phase, "vanilla", until=300)
        with self.assertRaises(ValueError):
            build(root, "restore", "vanilla")
        with self.assertRaises(ValueError):
            gate(root, meta, [])

    def test_replica(self):
        from types import SimpleNamespace

        from a100.restore import check_replica

        incoming = torch.arange(32).reshape(8, 4).float()
        for rank in (0, 1):
            table = SimpleNamespace(weight=incoming.chunk(2)[rank].clone().bfloat16())
            model = SimpleNamespace(model=SimpleNamespace(embed_tokens=table), lm_head=table)
            check_replica(model, incoming, rank, 2)
            with self.assertRaisesRegex(ValueError, "differs"):
                check_replica(model, incoming, 1 - rank, 2)
            model.lm_head = SimpleNamespace(weight=table.weight.clone())
            with self.assertRaisesRegex(ValueError, "untied"):
                check_replica(model, incoming, rank, 2)
