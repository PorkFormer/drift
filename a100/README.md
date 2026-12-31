# Qwen3-4B Vanilla DAPO 的 E/H 更新滤波

[Fixed L2 与 Directional Accumulation Constraint · 实现、配置与训练指标](l2_dac/README.md)

[现场清单](evidence/checkpoint_inventory.csv) · [技术核验报告](REPORT_ZH.md) · [原训练接入补丁](verl.patch) · [逐更新字段](update_metrics_columns.csv)

## 设计与限制

只支持当前工程的 FSDP1、`use_orig_params=false`、单一全局分片组、共享 E/H、FP32 主参数和原生 AdamW。适配器检查 FSDP 主参数及共享参数元数据、优化器对象身份、分片完整覆盖和实际存储地址。不满足条件立即停止。未绑权、其他 master weight 方案和 FSDP2 需要独立适配。

- `adapter.py` 在原生裁剪后、AdamW 前缓存 E/H 本地片段。之后读取含 decay 的候选增量，用 Adam step 验证实际更新。只在触发时写回。原生 scaler、scheduler、rollout 同步调用保持不变。
- `filters.py` 将跨行片段局部补零，计算全局 Uv 和 Uᵀu。每轮只归约词表维度和 hidden 维度向量。用 20261217 加全局 Adam 更新编号播种独立生成器，热启动时混入 5% 随机方向。最多 64 轮，要求相对残差 ‖Uᵀu−σv‖/σ ≤ 1e−4。残差衡量近似奇异对的质量，无法证明取得全局最大奇异值。高集中度（ρ > 0.95）直接累积残差矩阵能量。候选非有限或写回误差超出 ε₃₂‖W_actual‖ 时终止。有限候选未收敛时，Vanilla 原样接受并保留上次有效方向，标记 spectral_nonconvergence。两种处理组记录 failure.jsonl 后立即终止，不重试。此时 AdamW 已执行，不可继续使用该进程中的参数。
- `vanilla` 只做谱诊断。`spectral_soft` 在 τ=0.8、α=0.5、floor=0 下削减主项超额的一半，输出 ρ 仍可高于 0.8。`scalar_matched` 用自身当前候选的假想谱滤波后范数确定比例。三个分支各自采样。
- `uniform_half` 仅供数学诊断。第二阶段的 `RightBudget` 保存固定 v、W_ref v、半径与实际 z，按真实权重重新测量。未启用在线方向选择和预算标定。
- `runtime.py` 将 rank 0 的逐更新记录和同一 PPO 外层步的指标合并。有效组比例按保留 batch 中至少有一个有效 token 优势非零的 UID 占比计算。截断率沿用保留样本的 response_length/clip_ratio。每步的外层指标重复在对应更新行，统计时按外层步去重。禁用和零增量时谱字段可空。

## 在 HPC4 复核

在 drift 根目录使用下列入口。登录节点只导出锁定源码并应用补丁。调度作业在独立 `runs/<jobid>/` 目录运行，`source` 链接到相应的冻结副本，原始日志在 `runs/<jobid>.out`。CPU 作业默认使用 debug 分区，也可设 `CPU_PARTITION=gpu5` 只申请 CPU，GPU 小测通过 yhrun 等待分配最多约 60 秒。不要手动设置物理 GPU 编号。

```bash
bash scripts/a100_submit.sh inventory
bash scripts/a100_submit.sh cpu
bash scripts/a100_submit.sh fsdp-cpu
bash scripts/a100_submit.sh gpu
```

清单只读取可信历史目录。模型用存储元数据盘点，优化器读取 moments 元数据及 step 标量，extra 和 data.pt 在 CPU 节点加载。刷新清单会在新作业目录生成文件，不覆盖已审阅的清单。

## 独占整机训练

A100 与 A800 在任务中等价。训练须独占单机八张同型号 80GB 卡，提交前检查节点预约和占用，回执记录真实型号。同一轮各阶段保持相同硬件并校验实现哈希。跨版本接续仅接受已审阅的版本组合。单卡评测和 CPU 分析独立调度。

本轮 gsn20 使用个人整机预约，已通过 `bash scripts/gsn20_continue.sh --archived` 验收 4108318、4108339 和 4108548–4108550，直接使用各自的 S156，按门禁依次续训。参见[本轮状态](DRIFT_S150_S200_Analysis_ZH.md)，不要重复提交。

### gsn20 八卡短测

持有对应个人预约时，可用 `bash scripts/gsn20_short.sh noop vanilla` 在 gpu5 的 gsn20 申请 8×A800、64 核、800G。后续 restore 和 smoke 的参数沿用下方示例，将 `bash scripts/a100_submit.sh train` 换为 `bash scripts/gsn20_short.sh`。每次等待前置回执完成。此入口仅支持短测。若需要手动接续正式训练，请从 No-op 开始统一使用下方同一目标的入口。实测见[技术报告](REPORT_ZH.md)。

## 后续 A100 运行入口

以下命令会提交新作业。默认申请 gpu1 独占 A100，使用 gsn20 独占 A800 时先执行 `export DRIFT_TARGET=gsn20`，全程保留该变量并使用本人的有效预约。示例中的作业目录变量均使用绝对路径。每个训练任务申请 64 CPU、800G 主存。当前配置每个完整快照约 66 GB，正式阶段每分支保存五次，三分支约 990 GB，另需短测与日志空间。开始前核查配额。

```bash
bash scripts/a100_submit.sh train noop vanilla
# 完成后将 NOOP 指向该作业目录，新作业重载 S152 并更新到 S153
bash scripts/a100_submit.sh train restore vanilla --resume "$NOOP/checkpoints/global_step_152" --passed "$NOOP"
# 完成后将 RESTORE 指向重载作业目录
for arm in vanilla spectral_soft scalar_matched; do
  bash scripts/a100_submit.sh train smoke "$arm" --passed "$RESTORE"
done
# 三个短测均通过且开销可接受后，将 SMOKE_* 指向对应作业目录
for arm in vanilla spectral_soft scalar_matched; do
  bash scripts/a100_submit.sh train formal "$arm" --passed "$SMOKE_V" "$SMOKE_S" "$SMOKE_M"
done
```

本轮使用分段续训。各组 Smoke 独立从 S150 更新 96 次，正式阶段通过 `--resume "$ARM_SMOKE/checkpoints/global_step_156"` 指定同组快照，仍须通过三组 `--passed` 验收。续训从 Adam 2496、scheduler 156 开始，新增 704 次更新至 Adam 3200。分析合并前后两段更新、训练指标和 GPU 成本，重载时重复的 S156 验证保留在原始日志。归档路径锁定旧清单和审阅过的新实现，校验历史八卡记录、更新表及八份热启动方向。旧版同候选距离仅在谱估计有效、未越阈且未触发时由恒等关系推导。恢复检查保留 `partial_resume` 标记。

未指定续训时，noop、smoke、formal 默认从 S150 独立恢复，分别停在 S152、S156、S200，计划新增 32、96、800 次 Adam 更新。按真实计数逐步核对，出现跳步保留 JSONL 并终止公平对照。仅调整保存频率、恢复与输出路径、实验名及 Ray 临时目录，保留原 300 步 schedule。正式阶段每 10 步保存。延长至 S250 或 S300 时三组使用相同的 `--until 250` 或 `--until 300`，可追加本组上阶段的 `--resume`。按 66 GB/次另计存储。需要恢复同一阶段的中断分支时，追加 `--resume /绝对路径/checkpoints/global_step_N`，仍需原阶段的 `--passed`，不会自动选择其他分支或回退到新优化器。

检查 `source/manifest.sha256`、`filter_config.json`、`resolved.yaml`、`restored.jsonl`、`restore_ranks.json`、`restore_data.json`、`update_summary.json`、`updates.jsonl`、`update_metrics.csv`、`metrics.jsonl`、每个 actor 下的 `filter_state_rank_*.pt`。短测还应在 vLLM 日志中核查各 TP rank 的 `ROLLOUT_REPLICA_PASS`。通过核对才写 `completed.json`。下一阶段核对回执、实现哈希、原配置哈希和硬件。技术通过不能证明数学能力提升。

## 独立评测

起点及每个正式保存点用相同的单卡协议，参数为原生 global_step 目录。比较参数依次为基线、处理组的**评测作业目录**。

```bash
CHECKPOINT=$(realpath ../experiments/qwen3_4b_vanilla_dapo_8k_gsn1_s300_g256_from100/checkpoints/global_step_150)
# 只用 CPU，分别测试官方合并与已有 HF 导出
CPU_PARTITION=gpu5 bash scripts/a100_submit.sh eval-smoke "$CHECKPOINT" --force-merge
CPU_PARTITION=gpu5 bash scripts/a100_submit.sh eval-smoke "$CHECKPOINT"
# 以下为正式独立评测与配对比较
bash scripts/a100_submit.sh eval "$CHECKPOINT"
bash scripts/a100_submit.sh compare "$BASELINE_EVAL" "$TREATMENT_EVAL"
```

仅允许现场清单内快照或可追溯至 S150 的 runs 分支。缺少 safetensors 或指定 `--force-merge` 时，在当次作业临时目录按行拼合原始 FP32 权重，评测进程退出时清理临时整模；已有导出损坏时直接拒绝。两条路径都逐张量核对 8 个原生分片，保存来源和 SHA-256 到 `weights.json`。CPU 单题仅贪心生成最多 16 token 并写 `smoke.json`。完整评测才生成 `evaluation.json`，比较前核对回执哈希、checkpoint 和 HF 路径。

复用原仓库的 panel、worker、协议锁及打分器。MATH128、AIME60 分开，每题四个固定种子，最大 8192 token，单次评测共 752 条回答。输出保留逐题 token 和打分。比较时先按题平均，再对同题差值有放回抽样 10000 次，种子 42，报告百分位 95% 区间。指标为 Pass@1、生成长度、触顶率和有效提取率，差值方向为处理组减基线。训练奖励与 entropy 取训练日志。先判断同点 Vanilla 有没有继续退化，再比较谱分支与等局部范数缩步分支。

### 每个 PPO 步的实际 E/H 净位移

新建训练作业默认启用 [StepSpectrum](ppo_spectrum.py)。在同一步的第一次 AdamW 更新前保留共享 E/H 的 FP32 主权重分片，第 16 次实际写回后计算差值 U。起点对应 rollout 发布版本 t−1 的训练端主权重，未读取 vLLM 低精度副本。以 FP64 分块累加 UᵀU，跨分片行先拼合，rank 0 求特征分解并检查迹、半正定性和残差。诊断不参与滤波决策。

- 作业目录的 `ppo_spectrum.jsonl` 和 `ppo_spectrum.csv` 每步各一行。记录步号、版本、更新区间、总能量、σ₁、E₁、其余能量和 ρ。零位移时占比与方向留空。
- `ppo_right_<步号>.npy` 保存单位右奇异向量。`ppo_right_cosine` 是相邻方向内积绝对值，进程首步、任一方向缺失或首两特征值相对间隔不超过 1e−10 时留空。
- 设 dᵢ 为第 i 次实际写回差值的 Frobenius 范数。`ppo_net_over_path` 为 ‖U‖F / Σdᵢ，`ppo_coherence` 为 (‖U‖F² − Σdᵢ²) / (2Σᵢ<ⱼ dᵢdⱼ)，即按范数乘积加权的两两更新余弦。分母为零时留空。
- 每卡常驻一份步首分片，本轮均分约 185.5 MiB，另有临时 Gram 矩阵和分块。`ppo_analysis_ms` 记录 rank 0 计算至向量落盘耗时，单独于 `filter_ms`。每 10 步完整保存的策略不变。
- 结束时检查步数、更新边界、向量和残差，写入 `completed.json` 的 `ppo_spectrum_steps`。后处理 training 生成 `ppo_spectrum.csv` 和 `ppo_spectrum.png`，仅覆盖实际记录段。`per_step.csv` 仍是按步聚合的单次更新统计。

### V2 累计谱实验

入口见 [S170 决策](../scripts/v1_s170.py)、[单次提交](../scripts/gsn20_v2.sh)、[分支验收](../scripts/v2_gate.py) 和 [V2 方案](V2_ZH.md)。这些脚本绑定本轮的作业与归档，不要重复提交。V2 的三个干预分支和独立诊断各自从原始 S150 恢复。完整 PPO 步边界可恢复，步内保存会报错。正式检查点每 10 步写出 FSDP 原生模型、优化器、extra、数据游标、滤波状态、配置和 tokenizer，不导出 HF 模型权重。独立评测按需临时重建，窗口分析直接读取 FP32 分片。
