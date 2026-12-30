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

## gsn20 八卡短测

持有对应个人预约时，可用 `bash scripts/gsn20_short.sh noop vanilla` 在 gpu5 的 gsn20 申请 8×A800、64 核、800G。后续 restore 和 smoke 的参数沿用下方示例，将 `bash scripts/a100_submit.sh train` 换为 `bash scripts/gsn20_short.sh`。每次等待前置回执完成。此入口仅支持短测，正式训练仍要求 A100 和对应硬件的短测证明。实测见[技术报告](REPORT_ZH.md)。

## 后续 A100 运行入口

以下命令会提交新作业。本次交付未运行这些阶段。示例中的作业目录变量均使用绝对路径。训练要求 8×A100 80GB、单机 64 CPU、800G 主存。当前配置每个完整快照约 66 GB，正式阶段每分支保存五次，三分支约 990 GB，另需短测与日志空间。开始前核查配额。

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

noop、smoke、formal 默认从 S150 独立恢复，分别停在 S152、S156、S200，计划新增 32、96、800 次 Adam 更新。按真实计数逐步核对，出现跳步保留 JSONL 并终止公平对照。仅调整保存频率、恢复与输出路径、实验名及 Ray 临时目录，保留原 300 步 schedule。正式阶段每 10 步保存。延长至 S250 或 S300 时三组使用相同的 `--until 250` 或 `--until 300`，可追加本组上阶段的 `--resume`。按 66 GB/次另计存储。需要恢复同一阶段的中断分支时，追加 `--resume /绝对路径/checkpoints/global_step_N`，仍需原阶段的 `--passed`，不会自动选择其他分支或回退到新优化器。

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

仅允许现场清单内快照或可追溯至 S150 的 runs 分支。缺少 safetensors 或指定 `--force-merge` 时，在当次作业目录内调用冻结版 verl 合并；已有导出损坏时直接拒绝。两条路径都逐张量核对 8 个原生分片，保存来源和 SHA-256 到 `weights.json`。CPU 单题仅贪心生成最多 16 token 并写 `smoke.json`。完整评测才生成 `evaluation.json`，比较前核对回执哈希、checkpoint 和 HF 路径。

复用原仓库的 panel、worker、协议锁及打分器。MATH128、AIME60 分开，每题四个固定种子，最大 8192 token，单次评测共 752 条回答。输出保留逐题 token 和打分。比较时先按题平均，再对同题差值有放回抽样 10000 次，种子 42，报告百分位 95% 区间。指标为 Pass@1、生成长度、触顶率和有效提取率，差值方向为处理组减基线。训练奖励与 entropy 取训练日志。先判断同点 Vanilla 有没有继续退化，再比较谱分支与等局部范数缩步分支。
