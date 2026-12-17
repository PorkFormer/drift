"""torchrun with 3 Gloo ranks. Exercise row splits and a rank without E/H."""

import torch
import torch.distributed as dist

from a100.filters import RightBudget, Rule, Slice, filter_update

from . import update_filters_reference as ref


def production_shape(rank):
    """Synthetic rank-one E/H shard. No checkpoint or optimizer involved."""
    import json
    import time
    from pathlib import Path

    from a100.audit import summarize

    m, n = 151936, 2560
    start, stop = (m * i // 3 for i in (rank, rank + 1))
    layout = Slice(start * n, (stop - start) * n, (m, n), dist.group.WORLD)
    delta = torch.full((layout.size,), 1.0 / 1024)
    out = Path("synthetic")
    if not rank:
        out.mkdir()
    for i in range(5):
        begin = time.perf_counter()
        accepted, info, _ = filter_update(layout, delta, Rule("spectral_soft"), update=2401 + i)
        info.update(layout.stats(), filter_ms=1000 * (time.perf_counter() - begin))
        assert info["filter_triggered"] and info["collectives"] >= 6
        assert abs(info["reduction_fraction"] - 0.5) < 0.001
        info["norm_fro_actual"] = layout.norm(accepted)
        layout.stats()
        del accepted
        if not rank:
            with (out / "updates.jsonl").open("a") as f:
                f.write(json.dumps(info) + "\n")
    if not rank:
        print("SYNTHETIC_SHAPE_PASS", m, n, summarize(out))


def main():
    dist.init_process_group("gloo")
    try:
        torch.manual_seed(17)
        assert dist.get_world_size() == 3
        rank = dist.get_rank()
        u = torch.randn(11, 7, dtype=torch.float64)
        u[:, 2] *= 30
        for edges in ([0, 17, 48, 77], [0, 0, 37, 77], [0, 1, 3, 77]):
            lo, hi = edges[rank : rank + 2]
            part = u.flatten()[lo:hi]
            layout = Slice(lo, hi - lo, u.shape, dist.group.WORLD)
            spec = ref.spectral_filter(u.numpy())
            for kind, expected in (
                ("spectral_soft", spec),
                ("scalar_matched", ref.norm_matched_scalar(u.numpy(), spec)),
            ):
                out, info, warm = filter_update(layout, part, Rule(kind, tolerance=1e-10))
                torch.testing.assert_close(
                    out, torch.from_numpy(expected).flatten()[lo:hi], atol=1e-8, rtol=1e-8
                )
                assert info["filter_triggered"]
                budget = RightBudget.begin(layout, part, warm, 0.3)
                budget.commit(part + budget.propose(part))
                assert budget.z.norm() <= 0.30000001
        u = torch.diag(torch.tensor([1.0, 0.99, 0.001], dtype=torch.float64)).flatten()[
            rank * 3 : rank * 3 + 3
        ]
        out, info, _ = filter_update(
            Slice(rank * 3, 3, (3, 3), dist.group.WORLD), u, Rule("vanilla"), update=2401
        )
        assert out is u and info["status"] == "spectral_nonconvergence"
        if not rank:
            print("GLOO_ORACLE_PASS")
        production_shape(rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
