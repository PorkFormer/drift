# Fixed L2 与 Directional Accumulation Constraint

两次独立的 Qwen3-4B-Base DAPO 实验都从同一 S150 恢复模型、采样器、RNG 和学习率进度。8 个 rank 重新建立 AdamW 状态。每步保留 256 组，每组 8 条，回答上限 8192 token，每步 16 次 AdamW，学习率 1e-6，目标 S200。

| 实验 | 训练干预 | 记录 |
|---|---|---|
| Fixed L2，4164797 | Actor 计算策略损失前屏蔽异常尾端 | [配置](fixed_l2/config.json) · [S151–200](fixed_l2/stability.csv) · [固定评测对 Vanilla S200](fixed_l2/vs_vanilla.json) |
| Directional Accumulation Constraint，4181550 | 每个 PPO 步结束时修正全局净位移 | [配置](direction10/config.json) · [S151–200](direction10/stability.csv) · [逐步投影](direction10/direction.jsonl) |

方向实验在 S161 首次投影，到 S200 共投影 27 次。见[完整评测](../constraints/dac/effect.json)。配置中的哈希指向当时的运行包。评测差异同时受到采样、优化器及终止策略影响。当前目录仅保存汇总数据，未包含权重、原始回答、训练样本或凭据。

## Fixed L2

[检测与屏蔽](../tailmask/quality.py) 按完整的 128-token 块检查。同一 ID 连续两块各出现至少 51 次，或两块替换字符占比各至少 12.5%，则从首块起屏蔽。单块内同一 ID 至少 96 次、替换字符占比至少 50%、空白字符占比至少 95%，或 113 个重叠 16-gram 中不同值不超过 22，也会触发。

[训练入口](../tailmask/train_tail.py) 固定 level=2。Actor 收到的优势副本在命中位置及其后置零，保留组内奖励、原始 response mask 和 token-mean 分母。训练同时使用 Mask267 和双终止符 151643、151645。验证使用 151643。每 5 步保存一次。

## Directional Accumulation Constraint

[方向投影](../radius/direction.py) 按 36×7 个投影矩阵与一次共享 Embedding/LM Head 拼接计算全局内积，排除归一化参数和分片 padding。前 9 步实际位移之和为 h，平方范数之和为 S，第 10 步候选净位移为 u。每步滑动检查。

- 当 ‖h+u‖²/(S+‖u‖²) > 1.95 且 ⟨u,h⟩ > 0，写回 u − 0.5 ⟨u,h⟩ h/‖h‖²。
- 其余情况保留 u。使用实际写回值更新历史，不改 AdamW 动量。阈值只控制触发，投影后仍可超过阈值。
- 单 EOS，关闭 L2、Mask267、Base 半径限制和谱修正。S160 开始检查，每 10 步保存。滑动历史保存在内存，不能仅凭磁盘 checkpoint 无损恢复控制器。

[阈值标定](../radius/DIRECTION_ZH.md) · [原始窗口表](calibration.csv)。本步的采样来自上一步权重，投影最早影响下一步的采样。

## HPC4 接入与验证

以下命令在仓库根目录准备运行包。训练和评测脚本须由调度器在个人预约的 gsn20 独占整机分配中执行。打包不会提交作业。

```bash
l2_pack=$(bash scripts/l2_stage.sh)
direction_pack=$(bash scripts/radius_stage.sh direction10)
```

| 阶段 | 调度器脚本及其参数 |
|---|---|
| 固定 L2 | `scripts/l2_job.sh "$l2_pack"` |
| L2 评测 | `scripts/tailmask_eval.sh "$l2_train_id"` |
| 方向训练 | `"$direction_pack/scripts/radius_job.sh" "$direction_pack" train` |
| 方向评测 | `"$direction_pack/scripts/radius_job.sh" "$direction_pack" eval "$direction_train_id"` |

这些是原 HPC4 工作区的实验入口，依赖同级 h100-training-plots 的指定 Git 版本、容器、原始 S150、数据和已归档的 runs 文件。L2 使用 4140932 的冻结源码与配置、4147534 的回放批次。方向训练另核验 4164797、4164801、4168621、4168622 的历史训练和评测回执。两者均检查历史 smoke 记录。单独克隆代码不能替代这些资产。方向评测使用 [Vanilla 末 20 步](vanilla_181_200.csv) 汇总历史对照。

在已有计算节点分配内，使用项目 PyTorch 容器运行以下测试。L2 检查读取原 S170 tokenizer，方向测试使用合成分片。

```bash
export DRIFT_ROOT="$PWD" PYTHONPATH="$PWD:$PWD/a100/tailmask:${PYTHONPATH:-}"
python a100/tailmask/checks.py
python -m torch.distributed.run --standalone --nproc-per-node=3 -m a100.radius.test_direction
```
