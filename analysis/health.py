"""Extend displacement history in one CPU scheduler allocation, using original HF exports."""

import csv
import json
import math
from collections import defaultdict
from contextlib import ExitStack

import matplotlib
from common import HERE, band, cfg, resolve, spec, table, tensors
from modules import HEAD, component, summarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = {0: resolve(spec["base"])}
for info in list(cfg["checkpoints"].values()) + spec.get("earlier", []):
    step = int(info["step"])
    if step in models:
        raise ValueError(f"Duplicate checkpoint step {step}")
    models[step] = resolve(info["path"])
steps = sorted(models)
intervals = sorted(set(zip(steps, steps[1:])) | {(0, s) for s in steps[1:]})
with ExitStack() as stack:
    views = {s: tensors(p, stack) for s, p in models.items()}
    assert all(set(v) == set(views[0]) for v in views.values())
    rows = defaultdict(lambda: defaultdict(list))
    for k in sorted(views[0]):
        broad, layer, fine = component(k)
        assert broad != "Other"
        tags = {broad, fine, "Total"}
        if broad != HEAD:
            tags.add("Backbone")
        if isinstance(layer, int):
            tags.update([band(layer), f"block_{layer}"])
        if k == "model.norm.weight":
            tags.add("Final Norm")
        slices = {s: v[k].get_slice(k) for s, v in views.items()}
        shape = slices[0].get_shape()
        assert all(v.get_shape() == shape for v in slices.values())
        n = math.prod(shape)
        stride = max(1, 2097152 // math.prod(shape[1:]))
        stats = defaultdict(list)
        norms = defaultdict(list)
        for i in range(0, shape[0], stride):
            x = {s: v[i : i + stride].float() for s, v in slices.items()}
            for s in steps[:-1]:
                norms[s].append(x[s].double().square().sum().item())
            for a, b in intervals:
                stats[a, b].append((x[b] - x[a]).double().square().sum().item())
        for a, b in intervals:
            item = dict(
                n=n, energy=math.fsum(stats[a, b]), start_norm_sq=math.fsum(norms[a])
            )
            for tag in tags:
                rows[a, b][tag].append(item)
out = []
for a, b in intervals:
    group = rows[a, b]
    total = group["Total"]
    n = sum(r["n"] for r in total)
    energy = math.fsum(r["energy"] for r in total)
    for tag, items in sorted(group.items()):
        out.append(dict(start=a, end=b, module=tag, **summarize(items, n, energy)))
# Cross-check independently computed PG and GD with the GPU results.
reference = {
    (r["interval"], r["module"]): r
    for f in ("parameter_displacement.csv", "layer_displacement.csv")
    for r in csv.DictReader((HERE / f).open())
}
for r in out:
    for rolepair in ("PG", "GD"):
        a, b = [cfg["checkpoints"][s]["step"] for s in rolepair]
        if (r["start"], r["end"]) == (a, b):
            old = reference[rolepair, r["module"]]
            assert all(
                math.isclose(r[m], float(old[m]), rel_tol=1e-10)
                for m in ("energy", "relative", "rms", "share")
            )
table("healthy_checkpoint_displacement.csv", out)
(HERE / "healthy_checkpoint_inputs.json").write_text(
    json.dumps({s: str(p) for s, p in models.items()}, indent=2)
)


def result(a, b, k):
    return next(r for r in out if (r["start"], r["end"], r["module"]) == (a, b, k))


d = steps[-1]
g = steps[-2]
normals = list(zip(steps[1:-2], steps[2:-1]))
contrasts = []
for a, b in normals:
    for k in rows[g, d]:
        n = result(a, b, k)
        t = result(g, d, k)
        contrasts.append(
            dict(
                normal=f"S{a}-S{b}",
                target=f"S{g}-S{d}",
                module=k,
                normal_relative=n["relative"],
                target_relative=t["relative"],
                relative_ratio=t["relative"] / n["relative"],
                energy_ratio=t["energy"] / n["energy"],
                share_change_pp=100 * (t["share"] - n["share"]),
            )
        )
table("healthy_vs_target.csv", contrasts)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, span, title in [
    (axes[0], list(zip(steps, steps[1:])), "Interval start as reference"),
    (axes[1], [(0, s) for s in steps[1:]], "Same base model as reference"),
]:
    for k in ("Total", HEAD, "Backbone", "Early", "Middle", "Late"):
        ax.plot(
            range(len(span)),
            [100 * result(a, b, k)["relative"] for a, b in span],
            marker="o",
            label=k,
        )
    ax.set_xticks(range(len(span)), [f"{a}–{b}" for a, b in span])
    ax.set_title(title)
    ax.set_ylabel("Relative displacement (%)")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "healthy_relative_change.png", dpi=160)
plt.close(fig)
text = [
    f"## 保存的健康 checkpoint 与 S{d} 的相对变化",
    "相对位移按 ‖终点−起点‖ / ‖起点‖ 计算。相邻区间衡量该段净变化，共同 Base 参照给出各 checkpoint 相对初始化的累计净变化。后者包含先前更新以及不同方向之间的抵消。",
    "| 区间 | 全模型相对位移 | E/H 相对位移 | Backbone 相对位移 | E/H 能量占比 |",
    "|---|---:|---:|---:|---:|",
]
for a, b in intervals:
    vals = [result(a, b, k)["relative"] for k in ("Total", HEAD, "Backbone")] + [
        result(a, b, HEAD)["share"]
    ]
    text.append(f"| S{a}→S{b} | " + " | ".join(f"{v:.4%}" for v in vals) + " |")
for a, b in normals:
    vals = [
        result(g, d, k)["relative"] / result(a, b, k)["relative"]
        for k in (HEAD, "Backbone")
    ]
    text.append(
        f"相较 S{a}→S{b}，S{g}→S{d} 的 E/H 相对位移为 {vals[0]:.2f} 倍，Backbone 为 {vals[1]:.2f} 倍。"
    )
text += [
    "逐层、投影及归一化结果见 healthy_checkpoint_displacement.csv 和 healthy_vs_target.csv。"
]
(HERE / "healthy_checkpoint_report.md").write_text(
    "\n\n".join(text[:2])
    + "\n\n"
    + "\n".join(text[2 : 4 + len(intervals)])
    + "\n\n"
    + "\n\n".join(text[4 + len(intervals) :])
    + "\n"
)
