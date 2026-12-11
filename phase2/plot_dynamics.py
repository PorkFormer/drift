"""Plot the directly measured adjacent checkpoint statistics."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .settings import output

with (output / "b256_direct.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
for ax, (key, label) in zip(
    axes.flat,
    [
        ("energy", "Squared displacement"),
        ("share", "Energy share"),
        ("cosine", "Adjacent-window cosine"),
        ("c_time", "Temporal accumulation"),
    ],
):
    for module in ("EH", "Backbone"):
        points = [
            (int(r["end"]), float(r[key]))
            for r in rows
            if r["module"] == module and r[key]
        ]
        if points:
            ax.plot(*zip(*points), marker="o", label=module)
    ax.set(xlabel="Checkpoint step", ylabel=label)
axes[0, 0].legend()
fig.savefig(output / "b256_dynamics.png", dpi=160)
