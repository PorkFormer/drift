import csv
import json
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .settings import output as here


def save(name, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


rows = list(csv.DictReader((here / "geometry_tokens.csv").open()))
by = {}
for r in rows:
    group = by.setdefault((float(r["alpha"]), float(r["beta"])), [])
    group.append(r)
assert len(by) == 13 and all(len(v) == 64 for v in by.values())
metrics = ("nll", "kl", "eos", "entropy")
surface = []
for (a, b), rr in sorted(by.items()):
    entry = dict(alpha=a, beta=b)
    for k in metrics:
        count = sum(int(r["nll_tokens" if k == "nll" else "tokens"]) for r in rr)
        entry[k] = (
            sum(float(r[k + "_sum"]) for r in rr) / count if count else float("nan")
        )
    surface.append(entry)
save("surface.csv", surface)
fig, axes = plt.subplots(2, 2, figsize=(8, 7), constrained_layout=True)
curves = []
for ax, k in zip(axes.flat, metrics):
    get = {(r["alpha"], r["beta"]): r[k] for r in surface}
    a = [0.0, 0.5, 1.0]
    z = np.array([[get[x, y] for x in a] for y in a])
    im = ax.imshow(z, extent=(-0.25, 1.25, -0.25, 1.25), origin="lower", aspect="auto")
    if np.isfinite(z).all() and z.max() > z.min():
        ax.contour(a, a, z, colors="white", linewidths=0.6)
    ax.set(xlabel="E/H alpha", ylabel="Backbone beta", title=k)
    fig.colorbar(im, ax=ax)
    for h in (0.5, 0.25):
        x = 0.5 - h
        y = 0.5 + h
        interaction = get[y, y] - get[x, y] - get[y, x] + get[x, x]
        curves.append(
            dict(
                metric=k,
                half_width=h,
                interaction=interaction,
                mixed_difference=interaction / (4 * h * h),
            )
        )
save("finite_differences.csv", curves)
fig.savefig(here / "functional_geometry.png")
gram = sum(
    np.array(r["gram"]) for r in json.loads((here / "logits_gram.json").read_text())
)
norm = np.sqrt(np.diag(gram))
save(
    "logits_terms.csv",
    [
        dict(
            term=k,
            norm=norm[i],
            head_cos=gram[i, 0] / norm[i] / norm[0],
            backbone_cos=gram[i, 1] / norm[i] / norm[1],
            cross_cos=gram[i, 2] / norm[i] / norm[2],
        )
        for i, k in enumerate(("head", "backbone", "cross"))
    ],
)


def layer_rows(records, **label):
    energy = {
        k: sum(r["hidden_energy"][k] for r in records)
        for k in records[0]["hidden_energy"]
    }
    numeric = sorted((k for k in energy if k != "pre_final_norm"), key=int)
    levels = numeric[:-1] + ["pre_final_norm", numeric[-1]]
    return [
        dict(
            **label,
            position=i,
            hidden=k,
            next_hidden=j,
            ratio=math.sqrt(energy[k] / energy[j]) if energy[j] > 0 else None,
        )
        for i, (k, j) in enumerate(zip(levels, levels[1:]))
    ]


layers = []
grad = []
cross = []
for s in (150, 200, 250, 300):
    d = json.loads((here / f"gradient_S{s}.json").read_text())
    grad.append(
        dict(
            step=s,
            EH_share=d["eh_share"],
            D_EH=d["sum_group_energy"]["EH"],
            D_B=d["sum_group_energy"]["Backbone"],
            C_EH=d["coherence"]["EH"],
            C_B=d["coherence"]["Backbone"],
        )
    )
    layers += layer_rows(d["trajectories"], step=s)
for s in (150, 300):
    rows = json.loads((here / f"vjp_S{s}.json").read_text())
    for src in (150, 300):
        for unit in (True, False):
            group = [r for r in rows if (r["source"], r["unit"]) == (src, unit)]
            if not group:
                continue
            cross += layer_rows(
                group,
                target=s,
                source=src,
                unit=unit,
                n=len(group),
                backbone_energy_sum=sum(r["backbone_energy"] for r in group),
            )
save("natural_layers.csv", layers)
save("gradient_aggregation.csv", grad)
save("vjp_layers.csv", cross)
f, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for step in (150, 200, 250, 300):
    group = [r for r in layers if r["step"] == step]
    axes[0].plot(
        [r["position"] for r in group], [r["ratio"] for r in group], label=f"S{step}"
    )
for src in (150, 300):
    for target in (150, 300):
        group = [
            r
            for r in cross
            if r["unit"] and (r["target"], r["source"]) == (target, src)
        ]
        axes[1].plot(
            [r["position"] for r in group],
            [r["ratio"] for r in group],
            label=f"J{target}, r{src}",
        )
for ax, title in zip(axes, ("Natural", "Unit signal VJP")):
    ax.set(xlabel="Layer boundary", ylabel="Pooled gradient norm ratio", title=title)
    ax.legend()
f.savefig(here / "gradient_propagation.png")
