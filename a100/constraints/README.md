# Qwen3-4B-Base · DAPO 约束实验

[公式和实验结果（两页 PDF）](Qwen3-4B_DAPO_constraints_formulas_20261231.pdf) · [训练终点](endpoints.csv) · [S200 固定评测](evaluation.csv) · [S170 与 S200 复现批次](replay_panel.csv)

从 S150 续训，每步包含 16 次 AdamW 更新。点击方法名查看运行配置和记录。训练列取最后完成的一步，评测列为 S200 的 Pass@1。表中截断率和正确率均为百分数。

| 方法 | 实现 | 训练作业 | 终点 | 奖励 | 训练截断 | MATH128 | AIME60 |
|---|---|---|---:|---:|---:|---:|---:|
| [Vanilla 复现](vanilla/) | [原始更新](../adapter.py) | 4108548 → 4112496 | 200 | −0.236 | 27.69 | 58.98 | 18.33 |
| [V1](v1/) | [单步谱约束](../filters.py) | 4108549 → 4128562 | 200 | −0.144 | 22.36 | — | — |
| [V2-A](v2a/) | [累计谱约束](../cumulative.py) | 4132943 | 200 | −0.233 | 30.18 | 60.16 | 19.17 |
| [V2-B](v2b/) | [增量谱约束](../cumulative.py) | 4137296 | 192 | −0.369 | 0.05 | — | — |
| [DASC](dasc/) | [末三层谱约束](../dasc/runtime.py) | 4154481 | 200 | −0.138 | 20.95 | 59.38 | 18.75 |
| [Radius](radius/) | [总位移半径](../radius/project.py) | 4168621 | 200 | −0.153 | 21.44 | 61.13 | 19.58 |
| [DAC](dac/) | [十步方向累积](../radius/direction.py) | 4181550 | 200 | −0.229 | 29.39 | 59.18 | 19.58 |
| [固定 L2](l2/) | [异常尾端屏蔽](../tailmask/quality.py) | 4164797 | 200 | +0.068 | 2.25 | 62.89 | 21.67 |

## 如何解读

- S181–200 平均训练截断率为固定 L2 3.05%、DAC 26.77%、Radius 28.70%、复现 Vanilla 29.02%。L2 同时启用了 Mask267 和双终止符。L2、Radius 和 DAC 重置了 Adam 状态。各分支独立运行，无法据此分离各组件的贡献，也没有验证 L2 与 DAC 联用。
- V1 缺少同口径固定评测。V2-B 在 S193 补采十批仍未凑足有效组，最后一次更新为 S192，最后保存到 S190。[失败记录](../results_s150_s200/s193_failure/README_ZH.md)显示，过早结束也能产生很低的截断率。
- 每题 4 次采样。PDF 中 Vanilla 训练列取复现分支，离线列取历史模型 4110769。历史模型与复现模型 4117566 的正确率相同，MATH / AIME 截断率分别为 31.84% / 65.00% 和 35.55% / 62.92%。DASC 配对比较使用复现模型，L2、Radius、DAC 使用历史模型。评测表保留两行来源各自的作业号和题集。
- [DASC](dasc/paired_vs_Vanilla.json)、[Radius](radius/effect.json)、[DAC](dac/effect.json)、[L2](l2/vs_original.json) 提供题级配对结果。DAC 两项正确率差异的 95% 区间均包含零。

## 记录与复现

每个训练目录的 `*_filter_config.json` 和 `*_resolved.yaml` 分别为干预和训练配置。路径中的 `${HPC_HOME}` 代表原集群用户主目录，使用前替换。哈希对应原始运行文件。V1 和复现 Vanilla 在 S156 处分段，两段配置均保留。

`training.csv` 按 PPO 步记录奖励、截断率、回答长度、熵、梯度范数、动态采样接受率和生成批数。CSV 中的比率采用 0–1。V1 与 V2 保存逐次更新记录，DASC 保存控制器和谱统计，Radius 与 DAC 保存投影和窗口位移，L2 的 [stability.csv](l2/stability.csv) 区分原始采样、PPO 和屏蔽量。评测目录中的 `evaluation.json` 记录权重及题集哈希。

- [V1 启动与环境](../README.md) · [V2 配置与门控](../V2_ZH.md) · [DASC 补丁与训练](../dasc/README.md)
- [Radius](../radius/README_ZH.md) · [DAC 阈值](../radius/DIRECTION_ZH.md) · [L2 和 DAC 训练入口](../l2_dac/README.md)

脚本记录 HPC4 原实验环境和作业依赖。复现需要匹配的 verl 源码、容器、数据和起始检查点。L2、Radius 和 DAC 使用的共享源码目录为 `runs/4140932/source`。新检出时可在准备好相邻的 h100-training-plots 仓库后，用 `mkdir -p runs/4140932` 和 `bash scripts/a100_prepare.sh "$PWD/runs/4140932/source"` 在空路径重建。历史作业号和预约需要按实际环境调整。仓库不含模型权重或逐条生成文本。
