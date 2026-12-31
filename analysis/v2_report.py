"""Summarize only completed, independently verified V2 arms."""
import json
import sys
from pathlib import Path

import pandas as pd

from a100.compare import compare
from a100.site import ROOT
from a100.v2_audit import ARMS, validate_rows
from analysis.drift_s200 import OUT, load


def first(table, mask):
    selected = table.loc[mask]
    if selected.empty:
        return None
    row = selected.iloc[0]
    return [int(row.ppo_outer_step), int(row.global_optimizer_update)]


def events(rows, metrics):
    rho, cum = rows.rho_step, rows.rho_cum_before
    t = metrics.set_index("step").truncation
    start = t.rolling(5, min_periods=5).min().ge(.1)
    onset = int(start[start].index[0])-4 if start.any() else None
    trigger = first(rows, rows.filter_triggered)
    nonzero = first(rows, rows.norm_actual_minus_proposed.gt(0))
    return dict(single=first(rows, rho.gt(.8)), cumulative=first(rows, cum.gt(.8)),
                cumulative_only=first(rows, cum.gt(.8) & rho.le(.8)), trigger=trigger, nonzero=nonzero,
                sustained_truncation=onset,
                precedes=nonzero[0] < onset if nonzero and onset else None,
                triggers=int(rows.filter_triggered.sum()), amplified=int(rows.step_amplified.sum()),
                amplified_rate=float(rows.step_amplified.mean()),
                amplification_max=float(rows.step_amplification.max()),
                fallbacks=int(rows.spectral_nonconvergence.sum()),
                cum_excess=float(rows.excess.sum()), filter_ms=float(rows.filter_ms.mean()))


def show(value):
    return "未观测" if value is None else f"S{value[0]} / {value[1]}"


def report(jobs):
    if len(jobs) != len(ARMS):
        raise ValueError("missing arms")
    runs = ROOT / "runs"
    out = OUT / ("v2_" + jobs[0])
    out.mkdir(exist_ok=True)
    summary, evals = {}, {}
    lines = ["# V2 累计谱实验", "", "首次越阈按 ρ > 0.8。异常起点取连续五步截断率 ≥10% 的首步。"
             "S(t) 的写回最早影响 S(t+1) 的采样。单条轨迹不能识别因果。", "",
             "| 分支及作业 | 首次单步越阈 | 首次累计越阈 | 首次非零写回差异 | 异常起点 | 触发 | 范数放大 | 最大倍数 |",
             "|---|---|---|---|---|---|---|---|"]
    details = []
    for arm, job in zip(ARMS, jobs, strict=True):
        root = runs / job
        c = load(root / "completed.json")
        if c["rule"]["kind"] != arm or c["output"] != str(root):
            raise ValueError("wrong branch")
        validate_rows(root, c)
        folder = OUT / f"formal_{arm}_{job}"
        rows = pd.read_csv(folder / "per_update.csv")
        metrics = pd.read_csv(folder / "training.csv")
        net = pd.read_csv(folder / "ppo_spectrum.csv")
        windows = pd.read_csv(folder / "windows.csv")
        if (rows.global_optimizer_update.tolist() != list(range(2401, c["stop_step"]*16+1))
                or metrics.step.tolist() != list(range(150, c["stop_step"]+1))
                or net.ppo_outer_step.tolist() != list(range(151, c["stop_step"]+1))):
            raise ValueError("incomplete V2 time series")
        d = events(rows, metrics)
        summary[arm] = dict(d, job=job, implementation=c["implementation"], commit=c["drift_commit"])
        summary[arm]["train_stops"] = c.get("train_stop_token_ids", [151643])
        lines.append(f"| {arm} {job} | {show(d['single'])} | {show(d['cumulative'])} | {show(d['nonzero'])} | "
                     f"{d['sustained_truncation'] or '未观测'} | {d['triggers']}/{len(rows)} | "
                     f"{d['amplified_rate']:.2%} | {d['amplification_max']:.3f} |")
        details += [f"### {arm}", "", f"[逐更新](../{folder.name}/per_update.png) · "
                    f"[逐 PPO 步](../{folder.name}/ppo_spectrum.png) · [训练表现](../{folder.name}/training.png) · "
                    f"[窗口](../{folder.name}/windows.csv)", "",
                    f"累计越阈且单次未越阈首次见于 {show(d['cumulative_only'])}。"
                    f"幂迭代需回退的更新有 {d['fallbacks']} 次。平均处理用时 {d['filter_ms']:.2f} ms。", ""]
        for r in metrics[metrics.step.isin([160, 170, 180, 190, 200])].itertuples():
            w = windows[(windows.start == r.step-10) & (windows.end == r.step)].iloc[0]
            details.append(f"- S{r.step} 熵 {r.entropy:.3f}，奖励 {r.reward:.3f}，截断 {r.truncation:.2%}，"
                           f"在线 math_dapo {r.val_math_dapo:.2%}，前十步净位移能量 {w.energy:.5f}，ρ {w.rho:.2%}，"
                           f"无映射行占全局第一奇异分量能量 {w.unmapped_top1_share:.2%}。")
        tails = pd.read_csv(folder / "im_end.csv")
        nt = int(tails.actor_all_tail_ppo.sum())
        total = int(tails.actor_all_ppo.sum())
        details += ["", f"[结束标记后续写](../{folder.name}/im_end.png)  "
                    f"筛选前 {tails.generated_all_continued.sum()}/{tails.generated_all_trajectories.sum()} 条，"
                    f"保留后 {tails.actor_all_continued.sum()}/{tails.actor_all_trajectories.sum()} 条。"
                    f"首个标记后落在 PPO 掩码内的 token 共 {nt}/{total}（{nt/total:.3%}）。"
                    "掩码内的 token 不一定产生非零梯度。", "",
                    f"[无映射 ID](../{folder.name}/unmapped.png) 在 PPO 掩码内占 "
                    f"{tails.actor_all_unmapped_ppo.sum()/total:.2%}，触顶且末尾 1024 个 ID 全无映射共 "
                    f"{tails.actor_capped_unmapped_suffix_all.sum()} 条。", ""]
        if arm != ARMS[3]:
            evals[arm] = load(root / "postprocess_jobs.json")
            for step in ("170", "200"):
                receipt = load(runs / evals[arm][step] / "evaluation.json")
                if (receipt["checkpoint"] != str(root / "checkpoints" / ("global_step_"+step))
                        or receipt["implementation"] != c["implementation"]):
                    raise ValueError("wrong evaluated checkpoint")
    if len({tuple(s["train_stops"]) for s in summary.values()}) > 1:
        lines += ["", "训练终止协议发生变化。以下分支增加了 <|im_end|>，验证保持原 EOS。",
                  "、".join(a for a, s in summary.items() if 151645 in s["train_stops"]),
                  "跨协议差异同时包含采样变化，无法单独归因于滤波。跨协议的标量对照未做配对推断。"]
    diag = summary[ARMS[3]]
    result = "INCONCLUSIVE，未同时观察到两类越阈"
    if diag["single"] and diag["cumulative"]:
        diff = diag["single"][1] - diag["cumulative"][1]
        result = f"累计谱比单次谱早 {diff} 次更新" if diff > 0 else (
            "同一次更新越阈" if not diff else f"累计谱晚 {-diff} 次更新")
    lines += ["", "无干预诊断中，"+result+"。下表按题配对重采样 10000 次，随机种子 42。"
              "区间仅反映题目抽样不确定性。", "", "## 独立数学评测", "",
              "| 步 | 处理 | 基线 | 面板 | Pass@1 | 差值及 95% CI（百分点） |", "|---|---|---|---|---|---|"]
    comparisons = {}
    for step in ("170", "200"):
        for arm, jobs_by_step in evals.items():
            bases = {"S150": "4110708", "Vanilla": load(runs / "4112496/postprocess_jobs.json")[step]}
            if arm != ARMS[2] and summary[arm]["train_stops"] == summary[ARMS[2]]["train_stops"]:
                bases["累计标量"] = evals[ARMS[2]][step]
            if step == "200":
                bases["本组 S170"] = jobs_by_step["170"]
            for label, base in bases.items():
                pair = compare(runs / base, runs / jobs_by_step[step], v2_stage=summary[arm]["implementation"])
                comparisons[f"{arm}_{step}_vs_{base}"] = pair
                for dataset in ("MATH128", "AIME60"):
                    m = pair[dataset]["pass@1"]
                    lo, hi = m["paired_95"]
                    lines.append(f"| {step} | {arm} | {label} | {dataset} | {m['treatment']:.2%} | "
                                 f"{100*m['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |")
    lines += ["", "累计标量仅匹配 A 在同一累计候选上的范数。B 与标量组比较是探索性的。"
              "训练稳定性、数学能力与后续学习趋势分开解读。净位移能量本身不等于损伤。", "",
              "## 训练与净位移", ""] + details
    for name, data in (("events", summary), ("paired", comparisons)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    (out / "REPORT_ZH.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report(sys.argv[1:])
