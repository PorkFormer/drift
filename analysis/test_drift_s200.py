"""Run inside the scheduled analysis container."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from a100.site import ROOT, SOURCE
from analysis.drift_s200 import decompose
from scripts.drift_gate import onset, verify


def current_manifest():
    import subprocess
    # Match a100_prepare.sh including any newly added source files.
    command = next(line for line in (ROOT / "scripts/a100_prepare.sh").read_text().splitlines()
                   if line.startswith("sha256sum a100/")).split(" > ")[0]
    return subprocess.check_output(["bash", "-c", command], cwd=ROOT)


class TestAnalysis(unittest.TestCase):
    def test_v2_reporting(self):
        from scripts.v1_s170 import checkpoint
        from analysis.v2_report import events
        from a100.compare import protocol_files
        import pandas as pd
        checkpoint(ROOT / "runs/4112496")
        old = ROOT / "runs/4110708"
        frozen = protocol_files(old, json.loads((old/"evaluation.json").read_text()))
        with tempfile.TemporaryDirectory() as tmp:
            from a100.site import sha
            stage = Path(tmp) / "source"
            stage.mkdir()
            for name in ("analysis", "a100"):
                (stage / name).symlink_to(ROOT / name)
            manifest = stage / "manifest.sha256"
            manifest.write_bytes(current_manifest())
            self.assertEqual(frozen, protocol_files(Path(tmp), dict(implementation=sha(manifest))))
        rows = pd.DataFrame(dict(rho_step=[.65,.85], rho_cum_before=[.81,.88],
                                 ppo_outer_step=[151,151], global_optimizer_update=[2402,2403],
                                 filter_triggered=[True,True], norm_actual_minus_proposed=[.1,.1],
                                 step_amplified=[False,True], step_amplification=[.9,1.2],
                                 spectral_nonconvergence=[False,False], excess=[.2,.2], filter_ms=[4.,3.]))
        table = pd.DataFrame(dict(step=range(151,157), truncation=[.01]+[.2]*5))
        status = events(rows, table)
        self.assertEqual(status["cumulative_only"], [151,2402])
        self.assertTrue(status["precedes"])
        self.assertEqual(status["sustained_truncation"], 152)
        self.assertEqual(status["amplified_rate"], .5)

    def test_v1_stop(self):
        from scripts.v1_s170 import KEY, decision
        base = {"training/global_step": 170, "training/rollout_policy_version": 169}
        for value, expected in [(0., "stop"), (.2, "stop"), (.200001, "continue")]:
            self.assertEqual(decision({**base, KEY: value}), expected)
        for value in (float("nan"), -1, 1.1, None, True):
            with self.assertRaises(ValueError):
                decision({**base, KEY: value})
        with self.assertRaises(ValueError):
            decision({**base, KEY: .1, "training/global_step": 169})

    def test_observer_handoff(self):
        from scripts.drift_gate import previous_stage, verify_ppo
        stage, _ = previous_stage(ROOT / "runs/4112496/source")
        self.assertEqual(stage.resolve(), (ROOT / "runs/4128562/source").resolve())
        with self.assertRaises(ValueError):
            previous_stage(ROOT / "runs/4108548/source")
        with tempfile.TemporaryDirectory() as tmp:
            meta = dict(ppo_spectrum=True, ppo_spectrum_steps=1, resume_step=156, stop_step=157)
            row = dict(ppo_outer_step=157, rollout_version=156, updates=16, first_update=2497, last_update=2512)
            file = Path(tmp) / "ppo_spectrum.jsonl"
            file.write_text(json.dumps(row))
            verify_ppo(Path(tmp), meta)
            file.write_text(json.dumps(dict(row, last_update=2511)))
            with self.assertRaises(ValueError):
                verify_ppo(Path(tmp), meta)

    def test_ppo_production_shape(self):
        import pandas as pd
        from a100.filters import Slice
        from a100.ppo_spectrum import gram, spectrum
        from analysis.drift_s200 import plot
        m, n = 151936, 2560
        w = torch.zeros(m, n, dtype=torch.float32)
        w[:, 0] = 2
        w[::2, 1], w[1::2, 1] = 1, -1
        g = gram(Slice(0, m*n, (m, n)), torch.zeros_like(w).flatten(), w.flatten(), [])
        row, v = spectrum(g, None)
        self.assertAlmostEqual(row["ppo_E1"], 4*m)
        self.assertAlmostEqual(row["ppo_rho"], 0.8)
        self.assertAlmostEqual(abs(v[0].item()), 1.)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ppo_spectrum.png"
            plot(pd.DataFrame([dict(row, step=157)]), "step",
                 ["ppo_E1", "ppo_rho", "ppo_energy", "ppo_right_cosine"], out, "test")
            self.assertGreater(out.stat().st_size, 0)

    def test_gram(self):
        g = torch.Generator().manual_seed(73)
        x = torch.randn((77, 13), generator=g, dtype=torch.float64)
        d, v = decompose(x)
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        self.assertAlmostEqual(d["sigma1"], s[0].item(), places=10)
        self.assertAlmostEqual(d["Erest"], s[1:].square().sum().item(), places=9)
        self.assertAlmostEqual(abs(v.dot(vh[0]).item()), 1.0, places=10)

    def test_cancellation(self):
        a = torch.diag(torch.tensor([3.0, 1.0, 0.0], dtype=torch.double))
        b = torch.diag(torch.tensor([-3.0, 1.0, 0.0], dtype=torch.double))
        value, _ = decompose(a + b)
        self.assertAlmostEqual(value["sigma1"], 2)
        self.assertAlmostEqual(value["rho"], 1.0)

    def test_onset(self):
        with tempfile.TemporaryDirectory() as t:
            for count, expected in [(4, None), (5, 161)]:
                root = Path(t)
                (root / "metrics.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "step": i,
                                "data": {
                                    "response_length/clip_ratio": 0.1 if 161 <= i < 161 + count else 0.02
                                },
                            }
                        )
                        for i in range(151, 201)
                    )
                )
                self.assertEqual(onset(root), expected)

    def test_no_a800(self):
        p = ROOT / "runs/4108548"
        meta = json.loads((p / "completed.json").read_text())
        with self.assertRaisesRegex(ValueError, "A100 proof required"):
            verify(p, "smoke", "vanilla", meta["implementation"], SOURCE)

    def test_hardware_target(self):
        from types import SimpleNamespace

        from a100.train import verify_hardware

        cards = [SimpleNamespace(name="NVIDIA A800-SXM4-80GB", total_memory=80 * 2**30)] * 8
        verify_hardware(cards, "formal", "gsn20", "gsn20", "gpu5")
        for count, target, node, partition in (
            (7, "gsn20", "gsn20", "gpu5"),
            (8, "default", "gsn20", "gpu5"),
            (8, "gsn20", "gsn1", "gpu1"),
            (8, "gsn20", "gsn12", "gpu5"),
        ):
            with self.assertRaises(ValueError):
                verify_hardware(cards[:count], "formal", target, node, partition)

    def test_resume_smoke(self):
        from unittest.mock import patch
        from a100.train import build, gate, SMOKE_MANIFEST
        from a100.site import sha
        from scripts.drift_gate import segments, metrics

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            parent, out = base / "smoke", base / "formal"
            parent.mkdir()
            (out / "source").mkdir(parents=True)
            (parent / "source").symlink_to(ROOT / "runs/4111888/source")
            old = parent / "source/manifest.sha256"
            self.assertEqual(sha(old), SMOKE_MANIFEST)
            new = out / "source/manifest.sha256"
            new.write_bytes(current_manifest())
            for name in ("BASE", "DRIFT_HEAD"):
                (out / "source" / name).symlink_to(parent / "source" / name)
            # Read only the earlier smoke's small filter sidecars and file metadata.
            snapshot = parent / "checkpoints/global_step_156"
            # Use a real directory so resolve() retains the fixture lineage.
            snapshot.mkdir(parents=True)
            for name in ("actor", "data.pt"):
                (snapshot / name).symlink_to(ROOT / "runs/4108548/checkpoints/global_step_156" / name)
            prev = json.loads((ROOT / "runs/4111890/filter_config.json").read_text())
            prev["output"] = str(parent)
            (parent / "filter_config.json").write_text(json.dumps(prev))
            proof = dict(prev, actual_updates=96)
            (parent / "completed.json").write_text(json.dumps(proof))
            with patch("a100.weights.lineage"):
                cfg, meta = build(out, "formal", "vanilla", snapshot)
                self.assertEqual((cfg.trainer.total_training_steps, cfg.trainer.save_freq), (300, 10))
                self.assertEqual((meta["resume_updates"], meta["resume_step"]), (2496, 156))
                with self.assertRaises(ValueError):
                    build(out, "formal", "spectral_soft", snapshot)
                new.write_text(new.read_text().replace("a100/filters.py", "a100/other.py"))
                with self.assertRaisesRegex(ValueError, "training implementation changed"):
                    build(out, "formal", "vanilla", snapshot)
            meta.update(hardware=prev["hardware"], target=prev["target"], actual_updates=704)
            parents = [parent]
            for kind in ("spectral_soft", "scalar_matched"):
                other = base / kind
                other.mkdir()
                (other / "completed.json").write_text(json.dumps(
                    dict(proof, output=str(other), rule=dict(proof["rule"], kind=kind))))
                parents.append(other)
            gate(out, meta, parents)
            with self.assertRaises(ValueError):
                gate(out, dict(meta, resume_source=str(parents[1] / "checkpoints/global_step_156")), parents)
            (out / "completed.json").write_text(json.dumps(meta))
            self.assertEqual(segments(out, SOURCE), [parent, out])
            for path, lo, hi in ((parent, 150, 156), (out, 156, 200)):
                (path / "metrics.jsonl").write_text("\n".join(
                    json.dumps(dict(step=i, data={} if i == lo else {
                        "actor/entropy": 1, "response_length/clip_ratio": float(154 <= i <= 158)
                    })) for i in range(lo, hi + 1)))
            self.assertEqual(len(metrics([parent, out])), 51)
            self.assertEqual(onset(out, SOURCE), 154)
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write('\n{"step":200,"data":{}}')
            with self.assertRaises(ValueError):
                metrics([parent, out])

    def test_reuse_archived(self):
        from a100.train import build, gate, ARMS, ARCHIVED_ARMS
        from a100.site import sha
        from analysis.drift_s200 import update_table
        parents = [ROOT / "runs" / ARCHIVED_ARMS[k] for k in ARMS]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stage = out / "source"
            stage.mkdir()
            for name in ("BASE", "DRIFT_HEAD"):
                (stage / name).symlink_to(parents[0] / "source" / name)
            (stage / "manifest.sha256").write_bytes(current_manifest())
            for kind, parent in zip(ARMS, parents):
                path = parent / "checkpoints/global_step_156"
                cfg, meta = build(out, "formal", kind, path)
                meta.update(target="gsn20", hardware=["NVIDIA A800-SXM4-80GB"] * 8)
                gate(out, meta, parents)
                self.assertEqual(meta["resume_updates"], 2496)
                self.assertEqual(cfg.trainer.resume_from_path, str(path))
                self.assertEqual(cfg.trainer.save_freq, 10)
                rows = update_table(parent)
                self.assertEqual(len(rows), 96)
                self.assertTrue(rows.norm_spectral_minus_scalar.eq(0).all())
                self.assertTrue(rows.norm_actual_minus_proposed.eq(0).all())
                self.assertTrue(rows.distance_source.eq("inferred_identity_below_threshold").all())
            with self.assertRaises(ValueError):
                build(out, "formal", "vanilla", path)
