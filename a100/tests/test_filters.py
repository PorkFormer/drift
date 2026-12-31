import unittest

import numpy as np
import torch

from a100.filters import RightBudget, Rule, Slice, filter_update

from . import update_filters_reference as ref


class Filters(unittest.TestCase):
    def test_oracle(self):
        self.assertTrue(ref.self_check()["passed"])
        rng = np.random.default_rng(42)
        a = np.linalg.qr(rng.normal(size=(19, 7)))[0]
        b = np.linalg.qr(rng.normal(size=(7, 7)))[0]
        for spectrum in (
            [20, 2, 1, 0.5, 0.2, 0.1, 0.05],
            [5, 3, 2, 1, 1, 1, 0.5],
            [12] + [0] * 6,
            [0] * 7,
        ):
            raw = (a * spectrum) @ b.T
            u = torch.from_numpy(raw).flatten()
            layout = Slice(0, u.numel(), raw.shape)
            state = torch.get_rng_state()
            for alpha in (0.5, 1.0, 0.0):
                spec = ref.spectral_filter(raw, alpha=alpha)
                for kind, expected in (
                    ("spectral_soft", spec),
                    ("scalar_matched", ref.norm_matched_scalar(raw, spec)),
                    ("vanilla", raw),
                ):
                    out, info, _ = filter_update(layout, u, Rule(kind, alpha=alpha, tolerance=1e-11))
                    np.testing.assert_allclose(out.view(raw.shape), expected, atol=1e-9, rtol=1e-9)
                    self.assertAlmostEqual(info["norm_fro_filtered"], np.linalg.norm(expected), places=8)
                    if not info["filter_triggered"]:
                        self.assertIs(out, u)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertIs(filter_update(layout, u, Rule("spectral_soft", enabled=False))[0], u)
            self.assertTrue(torch.equal(filter_update(layout, u, Rule("uniform_half"))[0], u * 0.5))

    def test_failure(self):
        layout = Slice(0, 4, (2, 2))
        for bad in (float("inf"), float("nan"), 1.1):
            with self.assertRaises(ArithmeticError):
                filter_update(
                    layout,
                    torch.tensor([bad, 0.0, 0.0, 1.0]),
                    Rule("spectral_soft", iterations=1, tolerance=1e-10),
                )
        with self.assertRaises(ValueError):
            Rule("spectral_soft", alpha=-0.1)

    def test_direction_change(self):
        u = torch.diag(torch.tensor([1.0, 30.0, 0.1])).flatten()
        accepted, info, _ = filter_update(
            Slice(0, 9, (3, 3)), u, Rule("spectral_soft"), torch.tensor([1.0, 0.0, 0.0])
        )
        self.assertTrue(info["filter_triggered"])
        self.assertLess(accepted[4], 20.0)

    def test_budget(self):
        gen = torch.Generator().manual_seed(3)
        v = torch.randn(5, generator=gen, dtype=torch.float64)
        v /= v.norm()
        w = torch.randn(9, 5, generator=gen, dtype=torch.float64)
        origin = w.clone()
        layout = Slice(0, w.numel(), w.shape)
        rule = RightBudget.begin(layout, w.flatten(), v, 0.7)
        for _ in range(12):
            u = torch.randn(w.shape, generator=gen, dtype=w.dtype)
            expected, z = ref.right_subspace_budget(u.numpy(), v.numpy(), rule.z.numpy(), 0.7)
            result = rule.propose(u.flatten()).view_as(w)
            np.testing.assert_allclose(result, expected, atol=1e-12)
            self.assertLess(((result - u) @ (torch.eye(5) - torch.outer(v, v))).norm(), 1e-12)
            w += result
            rule.commit(w.flatten())
            rule = RightBudget(layout, **rule.state_dict())
            np.testing.assert_allclose(rule.z, z, atol=1e-12)
            self.assertLessEqual(((w - origin) @ v).norm(), 0.7 + 1e-12)
        with self.assertRaises(ArithmeticError):
            rule.commit((w + 100 * torch.outer(torch.ones(9, dtype=w.dtype), v)).flatten())

    def test_issue_1_near_degenerate(self):
        from a100.filters import FilterFailure

        u = torch.diag(torch.tensor([1.0, 0.99, 0.001], dtype=torch.float64)).flatten()
        layout = Slice(0, 9, (3, 3))
        out, info, warm = filter_update(layout, u, Rule("vanilla"), update=2401)
        self.assertIs(out, u)
        self.assertIsNone(warm)
        self.assertEqual(info["status"], "spectral_nonconvergence")
        self.assertIs(info["spectral_estimation_valid"], False)
        self.assertEqual(info["power_iterations"], 64)
        self.assertGreater(info["spectral_estimation_residual"], 1e-4)
        self.assertNotIn("sigma1_proposed", info)
        for kind in ("spectral_soft", "scalar_matched"):
            with self.assertRaises(FilterFailure) as failed:
                filter_update(layout, u, Rule(kind), update=2401)
            self.assertEqual(failed.exception.info["status"], info["status"])
            self.assertEqual(
                failed.exception.info["spectral_estimation_residual"],
                info["spectral_estimation_residual"],
            )
        for kind in ("vanilla", "scalar_matched", "spectral_soft"):
            with self.assertRaises(FilterFailure) as bad:
                filter_update(layout, u * float("inf"), Rule(kind))
            self.assertEqual(bad.exception.info["status"], "nonfinite_proposal")

    def test_status_and_estimate(self):
        for expected, ratio in (("filtered", 0.1), ("no_trigger", 0.6)):
            x = torch.diag(torch.tensor([1.0, ratio, 0.01], dtype=torch.float64))
            for kind in ("spectral_soft", "scalar_matched"):
                _, info, _ = filter_update(Slice(0, 9, x.shape), x.flatten(), Rule(kind))
                self.assertEqual(info["status"], expected)
                self.assertTrue(info["spectral_estimation_valid"])
                self.assertAlmostEqual(
                    info["sigma1_proposed"], torch.linalg.svdvals(x)[0].item(), places=6
                )

    def test_same_candidate(self):
        for ratio in (0.1, 0.6):
            delta = torch.diag(torch.tensor([1.0, ratio, 0.01], dtype=torch.float64)).flatten()
            layout = Slice(0, 9, (3, 3))
            runs = [
                filter_update(layout, delta, Rule(k), update=2401)
                for k in ("vanilla", "spectral_soft", "scalar_matched")
            ]
            self.assertIs(runs[0][0], delta)
            distance = torch.linalg.vector_norm(runs[1][0] - runs[2][0]).item()
            self.assertEqual(distance > 0, ratio == 0.1)
            for _, row, _ in runs:
                self.assertAlmostEqual(row["norm_spectral_minus_scalar"], distance, places=12)
