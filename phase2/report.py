"""Build a Markdown report from the completed Phase II analysis tables."""

import csv

from .settings import output

sections = [
    (
        "E1 · 题级配对效应",
        "functional_effects.csv",
        ["panel", "condition", "effect", "metric", "estimate", "lo", "hi"],
        "functional_interactions.png",
    ),
    (
        "E2 · 端点净位移",
        "b256_direct.csv",
        [
            "start",
            "end",
            "module",
            "energy",
            "share",
            "rms",
            "relative",
            "cosine",
            "c_time",
        ],
        "b256_dynamics.png",
    ),
    (
        "E3 · 跨模块有限差分",
        "finite_differences.csv",
        ["metric", "half_width", "interaction", "mixed_difference"],
        "functional_geometry.png",
    ),
    (
        "E4 · 梯度能量与聚合",
        "gradient_aggregation.csv",
        ["step", "EH_share", "D_EH", "D_B", "C_EH", "C_B"],
        "gradient_propagation.png",
    ),
]
lines = ["# Finding 1 Phase II", ""]
for title, filename, columns, image in sections:
    lines.extend([f"## {title}", ""])
    path = output / filename
    if not path.is_file():
        lines.extend([f"等待生成 `{filename}`。", ""])
        continue
    lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if filename == "functional_effects.csv" and row["metric"] not in (
                "pass1",
                "cap",
            ):
                continue
            lines.append("| " + " | ".join(row[c] for c in columns) + " |")
    lines.extend(["", f"[完整数据]({filename})", ""])
    if (output / image).exists():
        lines.extend([f"![{title}]({image})", ""])
lines.extend(
    [
        "## 解释范围",
        "",
        "题级 bootstrap 保留同一道题全部种子和条件。二阶有限差分取决于步长。净位移、固定面板梯度与自由生成分别衡量不同的量。B64、B128 缺少独立训练轨迹，跨 batch 的因果比较仍待验证。",
    ]
)
(output / "finding1_phase2_report.md").write_text("\n".join(lines) + "\n")
