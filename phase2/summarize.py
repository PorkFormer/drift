"""Question-paired bootstrap, preserving each question's four seeded responses."""

import csv
import itertools
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .conditions import conditions, name
from .settings import output as here
from .settings import panel_file

panel = json.loads(panel_file.read_text())
metrics = (
    "pass1",
    "cap",
    "mean_length",
    "extraction_failure",
    "eos",
    "non_eos_special",
)
cells = {}
rows = []
effects = []


def bootstrap(x, draws):
    means = x[draws].mean(axis=1)
    return (x.mean(axis=0), *np.percentile(means, [2.5, 97.5], axis=0))


def append(store, panel, condition, effect, x, draws):
    estimates = bootstrap(x, draws)
    for j, k in enumerate(metrics):
        store.append(
            dict(
                panel=panel,
                condition=condition,
                effect=effect,
                metric=k,
                estimate=estimates[0][j],
                lo=estimates[1][j],
                hi=estimates[2][j],
            )
        )


def save(f, rows):
    with (here / f).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


for ds in ("MATH128", "AIME60"):
    pp = [p for p in panel if (p["dataset"] == "MATH500") == (ds == "MATH128")]
    draws = np.random.default_rng(42).integers(0, len(pp), (10000, len(pp)))
    for c in [name(*key) for key in conditions()] + [
        "grid_a0.5_b0.5",
        "grid_a0.5_b0.0",
        "grid_a0.0_b0.5",
    ]:
        x = []
        for p in pp:
            group = []
            for s in p["seeds"]:
                r = json.loads(
                    (
                        here / "generations" / c / f"{p['question_id']}_{s}.json"
                    ).read_text()
                )
                assert (r["question_id"], r["seed"], r["condition"], r["dataset"]) == (
                    p["question_id"],
                    s,
                    c,
                    p["dataset"],
                )
                group.append(
                    [
                        r["correct"],
                        r["cap"],
                        r["length"],
                        r["invalid"],
                        r["eos"],
                        bool(r["non_eos_special"]),
                    ]
                )
            x.append(np.mean(group, axis=0))
        cells[c] = np.array(x)
        append(rows, ds, c, "level", cells[c], draws)
    for start in (150, 200):
        old, b, w, new = [
            cells[name(start, "tied", e, e, b)]
            for e, b in itertools.product((0, 1), repeat=2)
        ]
        out = {
            "Damage_EH": old - w,
            "Recovery_EH": b - new,
            "Damage_B": old - b,
            "Recovery_B": w - new,
            "EH_main": ((w - old) + (new - b)) / 2,
            "B_main": ((b - old) + (new - w)) / 2,
            "EH_x_B": new - w - b + old,
        }
        for effect, x in out.items():
            append(effects, ds, f"S{start}_S300_tied", effect, x, draws)
    for order in (1, 2, 3):
        for axes in itertools.combinations(range(3), order):
            contrast = sum(
                cells[name(150, "split", *v)] * np.prod([2 * v[i] - 1 for i in axes])
                for v in itertools.product((0, 1), repeat=3)
            ) / 2 ** (3 - order)
            append(
                effects,
                ds,
                "S150_S300_split",
                "_x_".join("EWB"[i] for i in axes),
                contrast,
                draws,
            )
save("functional_conditions.csv", rows)
save("functional_effects.csv", effects)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, ds in zip(axes, ("MATH128", "AIME60")):
    for start in (150, 200):
        for b in (0, 1):
            vals = [
                next(
                    r["estimate"]
                    for r in rows
                    if r["panel"] == ds
                    and r["metric"] == "pass1"
                    and r["condition"] == name(start, "tied", eh, eh, b)
                )
                for eh in (0, 1)
            ]
            ax.plot([0, 1], vals, "o-", label=f"S{start}, B={b}")
    ax.set(title=ds, xticks=[0, 1], xlabel="E/H source (old=0, S300=1)")
axes[0].set_ylabel("Pass@1")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(here / "functional_interactions.png")
