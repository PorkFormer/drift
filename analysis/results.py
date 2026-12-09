"""Analyze only fully paired panels. Run on a scheduler node."""

import csv
import itertools
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import HERE as here
from common import cfg


def write(name, rows):
    if rows:
        with (here / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def read(name):
    with (here / name).open() as f:
        return list(csv.DictReader(f))


def fig(name, labels, series):
    f, ax = plt.subplots(figsize=(max(6, min(14, len(labels) * 0.65)), 3.8))
    x = np.arange(len(labels))
    for i, (label, values) in enumerate(series.items()):
        ax.bar(
            x + (i - (len(series) - 1) / 2) * 0.8 / len(series),
            values,
            0.8 / len(series),
            label=label,
        )
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.legend()
    f.tight_layout()
    f.savefig(here / (name + ".png"), dpi=160)
    plt.close(f)


factors = ["E%dB%dW%d" % x for x in itertools.product(range(2), repeat=3)]
digits = np.array(list(itertools.product(range(2), repeat=3)))
disp = read("parameter_displacement.csv")


def energy(interval, k):
    return next(r for r in disp if r["interval"] == interval and r["module"] == k)


head = next(r["module"] for r in disp if r["module"].startswith("Shared"))
fig(
    "interval_energy",
    ["P → G", "G → D"],
    {
        k + " squared norm": [float(energy(i, k)["energy"]) for i in ["PG", "GD"]]
        for k in [head, "Backbone"]
    },
)
layers = read("layer_displacement.csv")
f, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
for ax, metric in zip(axes, ["energy", "rms", "relative"]):
    for span in ("PG", "GD"):
        rows = sorted(
            [r for r in layers if r["interval"] == span],
            key=lambda r: int(r["module"].split("_")[1]),
        )
        ax.plot(range(len(rows)), [float(r[metric]) for r in rows], label=span)
    ax.set_ylabel(metric)
    ax.legend()
axes[-1].set_xlabel("Transformer block")
f.tight_layout()
f.savefig(here / "layer_displacement.png")
plt.close(f)
report = [
    "# Finding 1 跨轨迹复现",
    "，".join(f"{k}=S{cfg['checkpoints'][k]['step']}" for k in "PGD"),
]
if (here / "optimizer_counts.json").exists():
    counts = json.loads((here / "optimizer_counts.json").read_text())
    steps = [{r["step"] for r in counts[k]} for k in "PGD"]
    assert all(len(s) == 1 for s in steps)
    p, g, d = [s.pop() for s in steps]
    report.append(
        f"各 rank 的 Adam 计数为 {p:g}、{g:g}、{d:g}，两段实际更新数分别为 {g - p:g}、{d - g:g}。"
    )
for k in (head, "Backbone"):
    a, b = [energy(i, k) for i in ("PG", "GD")]
    change = float(b["energy"]) / float(a["energy"]) - 1
    report.append(
        f"{k} 的参数占比 {float(b['parameter_fraction']):.2%}。绝对净位移能量 {float(a['energy']):.6g} → {float(b['energy']):.6g}（{change:+.2%}），占比 {float(a['share']):.2%} → {float(b['share']):.2%}。"
    )
report.append(
    "FP32 端点相减，FP64 累计平方和。共享权重只计一次。此量只描述端点净位移，逐步梯度和更新路径长度未测量。详见 parameter_displacement.csv 和 layer_displacement.csv。"
)
panel = (
    json.loads((here / "panel.json").read_text())
    if (here / "panel.json").exists()
    else []
)
cells = {}
results = []
questions = []
for folder in sorted((here / "generations").glob("*")):
    records = {}
    for file in folder.glob("*.json"):
        r = json.loads(file.read_text())
        key = (r["question_id"], r["seed"])
        assert key not in records and r["condition"] == folder.name
        records[key] = r
    for ds in ("MATH128", "AIME60", "AIME2024", "AIME2025"):
        pp = [
            p
            for p in panel
            if (
                p["dataset"] == "MATH500"
                if ds == "MATH128"
                else p["dataset"].startswith("AIME")
                if ds == "AIME60"
                else p["dataset"] == ds
            )
        ]
        if not pp or any(
            (p["question_id"], s) not in records for p in pp for s in p["seeds"]
        ):
            continue
        rows = [[records[p["question_id"], s] for s in p["seeds"]] for p in pp]
        y = np.array([sum(r["correct"] for r in rr) / len(rr) for rr in rows])
        cells[ds, folder.name] = y
        flat = sum(rows, [])
        length = [r["length"] for r in flat]
        results.append(
            dict(
                panel=ds,
                condition=folder.name,
                n=len(flat),
                pass1=y.mean(),
                mean_length=np.mean(length),
                p50=np.median(length),
                p90=np.percentile(length, 90),
                cap=np.mean([r["cap"] for r in flat]),
                invalid=np.mean([r["invalid"] for r in flat]),
                eos=np.mean([r["eos"] for r in flat]),
                other_special=np.mean([bool(r["non_eos_special"]) for r in flat]),
                abnormal_terminal=np.mean(
                    [bool(r["terminal_special"]) and not r["eos"] for r in flat]
                ),
                im_end_anywhere=np.mean(
                    ["<|im_end|>" in r["non_eos_special"] for r in flat]
                ),
            )
        )
        if ds in ("MATH128", "AIME60"):
            questions.extend(
                dict(
                    condition=folder.name,
                    dataset=p["dataset"],
                    question_id=p["question_id"],
                    correct_count=int(z * 4),
                    samples=4,
                )
                for p, z in zip(pp, y)
            )
write("factorial_results.csv", [r for r in results if r["condition"] in factors])
write("condition_metrics.csv", results)
write("question_counts.csv", questions)
effects = []
trans = []
endpoints = []


def contrast(ds, name, x):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = (
        x[rng.integers(0, len(x), (cfg["bootstrap_draws"], len(x)))].mean(axis=1) * 100
    )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(panel=ds, effect=name, pp=100 * np.mean(x), low=lo, high=hi)


for ds in ("MATH128", "AIME60", "AIME2024", "AIME2025"):
    yy = {k: v for (d, k), v in cells.items() if d == ds}
    if factors[0] not in yy or factors[-1] not in yy:
        continue
    g, d = yy[factors[0]], yy[factors[-1]]
    endpoints.append(contrast(ds, "D-G", d - g))
    for region, ind, rec in [
        (head, "E1B0W1", "E0B1W0"),
        ("Backbone", "E0B1W0", "E1B0W1"),
    ] + [
        (t, "G-" + t, "D-" + t)
        for t in (
            "Early",
            "Middle",
            "Late",
            "Attention",
            "MLP",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "Normalization",
        )
    ]:
        if ind in yy and rec in yy:
            for effect, x in [
                ("Damage", g - yy[ind]),
                ("Recovery", yy[rec] - d),
                ("Recovery-Damage", yy[rec] - d - g + yy[ind]),
            ]:
                trans.append(
                    dict(
                        module=region,
                        energy=float(energy("GD", region)["energy"]),
                        **contrast(ds, effect, x),
                    )
                )
    if not all(k in yy for k in factors):
        continue
    y = np.stack([yy[k] for k in factors])
    for axes in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        weights = (2 * digits[:, axes] - 1).prod(axis=1) / (2 ** (3 - len(axes)))
        effects.append(contrast(ds, "×".join("EBW"[i] for i in axes), weights @ y))
    for b in range(2):
        z = (
            y[(digits[:, 1] == b) & (digits[:, 2] == 1)]
            - y[(digits[:, 1] == b) & (digits[:, 2] == 0)]
        ).mean(axis=0)
        effects.append(contrast(ds, "HeadEffect_" + ("badB" if b else "goodB"), z))
write("endpoint_effects.csv", endpoints)
write("factorial_effects.csv", effects)
write("transplant_results.csv", trans)
write("displacement_vs_damage.csv", [r for r in trans if r["effect"] == "Damage"])
if effects:
    (here / "factorial_bootstrap.json").write_text(
        json.dumps(
            dict(
                unit="question within each reported panel; all conditions and seeds paired",
                seed=cfg["bootstrap_seed"],
                draws=cfg["bootstrap_draws"],
                interval="percentile 95%",
                effects=effects,
            ),
            indent=2,
        )
    )
if (here / "healthy_checkpoint_report.md").exists():
    report.append((here / "healthy_checkpoint_report.md").read_text())
report.append("## 固定面板功能实验")
report.append(
    "MATH500 固定随机抽取 128 题，AIME 2024/2025 各 30 题，4 个预设种子。按题平均正确样本比例估计 Pass@1。题级配对 bootstrap 使用 10000 次有放回重采样，种子 42，报告百分位 95% CI。交互采用差中差并对未参与轴取平均。"
)
for r in endpoints:
    if r["panel"] in ("MATH128", "AIME60"):
        verdict = (
            "检测到显著退化"
            if r["high"] < 0
            else "显著改善"
            if r["low"] > 0
            else "未检出明确退化"
        )
        report.append(f"{r['panel']} D 相对 G：{verdict}。")
for row in endpoints + effects:
    if row["panel"] in ("MATH128", "AIME60"):
        report.append(
            "{panel} {effect} {pp:+.2f} pp，95% CI [{low:+.2f}, {high:+.2f}]。".format(
                **row
            )
        )


def plot_ci(name, rs, field):
    if not rs:
        return
    f, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(rs))
    y = [r["pp"] for r in rs]
    ax.scatter(x, y)
    ax.vlines(x, [r["low"] for r in rs], [r["high"] for r in rs])
    ax.axhline(0, color="gray")
    ax.set_xticks(x, [r[field] for r in rs], rotation=30)
    ax.set_ylabel("Percentage points")
    f.tight_layout()
    f.savefig(here / (name + ".png"))
    plt.close(f)


for ds in ("MATH128", "AIME60"):
    rs = [r for r in results if r["panel"] == ds and r["condition"] in factors]
    if len(rs) == 8:
        fig(
            "factorial_" + ds,
            [r["condition"] for r in rs],
            {"Pass@1 (%)": [r["pass1"] * 100 for r in rs]},
        )
    for name, labels in [
        ("main_effects", ["E", "B", "W"]),
        ("head_context", ["HeadEffect_goodB", "HeadEffect_badB", "B×W"]),
    ]:
        plot_ci(
            name + "_" + ds,
            [r for r in effects if r["panel"] == ds and r["effect"] in labels],
            "effect",
        )
    rs = [r for r in trans if r["panel"] == ds and r["effect"] == "Damage"]
    if rs:
        labels = [r["module"] for r in rs]
        fig(
            "transplants_" + ds,
            labels,
            {
                name: [
                    r["pp"] for r in trans if r["panel"] == ds and r["effect"] == name
                ]
                for name in ("Damage", "Recovery")
            },
        )
        f, ax = plt.subplots()
        ax.scatter([r["energy"] for r in rs], [r["pp"] for r in rs])
        for r in rs:
            ax.annotate(r["module"], (r["energy"], r["pp"]))
        ax.set_xlabel("Squared net displacement")
        ax.set_ylabel("Damage (pp)")
        f.tight_layout()
        f.savefig(here / ("energy_damage_" + ds + ".png"))
        plt.close(f)
share = float(energy("GD", head)["share"])
conc = float(energy("GD", head)["concentration"])
report.append(
    f"## 假设判断\n\nH1-A：共享 E/H 占 {share:.2%} 位移能量，单位参数富集 {conc:.2f} 倍。"
    + (
        "支持能量主要集中于 E/H。"
        if share > 0.5
        else "部分支持单位参数富集，但总能量主要来自 Backbone。"
        if conc > 1
        else "不支持 E/H 位移集中。"
    )
    + " 与崩溃的联系取决于独立端点验证。"
)
for ds in ("MATH128", "AIME60"):
    by = {r["effect"]: r for r in effects if r["panel"] == ds}
    if not by:
        report.append(f"{ds} H1-B、H1-C 证据不足，完整配对条件尚未齐备。")
        continue
    eh = next(
        r
        for r in trans
        if r["panel"] == ds and r["effect"] == "Damage" and r["module"] == head
    )
    bb = next(
        r
        for r in trans
        if r["panel"] == ds and r["effect"] == "Damage" and r["module"] == "Backbone"
    )
    y = {k: v for (d, k), v in cells.items() if d == ds}
    diff = contrast(ds, "Damage(E/H)-Damage(B)", y["E0B1W0"] - y["E1B0W1"])
    opposite = (share > 0.5 and diff["high"] < 0) or (share < 0.5 and diff["low"] > 0)
    report.append(
        f"{ds} H1-B {'支持' if opposite else '证据不足'}。共享 E/H 与完整 Backbone 损伤分别为 {eh['pp']:+.2f}、{bb['pp']:+.2f} pp，两者差的 CI [{diff['low']:+.2f},{diff['high']:+.2f}]。"
    )
    positive = [by[k]["low"] > 0 for k in ("W", "HeadEffect_badB", "B×W")]
    report.append(
        f"{ds} H1-C "
        + ("支持" if all(positive) else "部分支持" if any(positive) else "证据不足")
        + "。平均有益、退化 Backbone 改善、特定补偿三项正向 CI 证据依次为 "
        + str(positive)
        + "。"
    )
missing = [
    ds + "/" + c
    for ds in ("MATH128", "AIME60")
    for c in factors + [b + "-" + s for b in "GD" for s in ("Early", "Middle", "Late")]
    if (ds, c) not in cells
]
report.append(
    "## 未完成项与资源\n\n"
    + (
        "尚缺完整生成：" + ", ".join(missing) + "。以调度日志和持久化生成数为准。"
        if missing
        else "P0/P1 面板已完成。"
    )
)
if (here / "gpu_hours.csv").is_file():
    acct = read("gpu_hours.csv")
    report.append(
        f"Slurm 资源合计 {sum(float(r['gpu_hours']) for r in acct):.4f} GPU-hours。"
    )
report.append(
    "异常结束统计按实际 tokenizer 区分 EOS、最后一个 token 为非 EOS 特殊符号、以及生成中出现角色结束标记。所有条件使用同一判定，达到上限的样本保留。condition_metrics.csv 含分母、长度分布和各类比例。"
)
for ds in ("MATH128", "AIME60"):
    for r in trans:
        if r["panel"] == ds and r["effect"] == "Recovery-Damage":
            report.append(
                f"{ds} {r['module']} 恢复减损伤 {r['pp']:+.2f} pp，95% CI [{r['low']:+.2f},{r['high']:+.2f}]。"
            )
report.append("随附图表")
for pic in sorted(here.glob("*.png")):
    report.append(f"![{pic.stem}]({pic.name})")
(here / "finding1_replication_report.md").write_text("\n\n".join(report) + "\n")
