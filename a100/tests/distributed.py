"""torchrun with 3 Gloo ranks. Exercise row splits and a rank without E/H."""

import torch
import torch.distributed as dist

from a100.filters import RightBudget, Rule, Slice, filter_update

from . import update_filters_reference as ref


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
        if not rank:
            print("GLOO_ORACLE_PASS")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
