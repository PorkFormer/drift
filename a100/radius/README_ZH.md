# Base 总位移半径实验

本次冻结包位于 `runs/radius-jQKVxs9R`。调度链为 4164797 固定 L2 → 4164801 固定评测 → 4168621 半径实验 → 4168622 半径评测，每段使用 afterok。训练与评测共用个人预约 gsn20，不并发运行。预检记录在 `runs/radius-preflight` 及 `runs/radius-verify-S150.log`。

## 更新规则

从原始 4037340 的 S150 加载模型、数据、RNG 和调度器，AdamW 从零开始。每步 16 次 AdamW，共 50 步。原始单 EOS 151643，保留 Vanilla DAPO 动态采样，移除双 EOS、Mask267、尾部屏蔽及谱干预。保留只读的 E/H 谱统计。原始 S150 对 Base 的距离为 2.797956。固定半径 3.47 取自健康 R5 S200 的近似距离，尚未验证最优性。

每次 AdamW 成功后，对 36 层各 7 个矩阵及共享 E/H 计算到原始 Qwen3-4B-Base 的欧氏距离。FSDP 分片去除 padding，绑权单计，Norm 参数不参与。若距离超过 R，全体 253 个矩阵统一写回 Base + (候选 − Base) × R / 距离。全局能量在 FP64 归约，FP32 回写后半径误差上限 1e-5。其他参数及优化器矩保持原生更新。

## 读数和验收

- `runs/4168621/restore_ranks.json` 应有 8 条空 Adam 状态记录，数据首批游标从 109056 前进 256。
- `radius.jsonl` 每次实际更新记录投影前后半径、缩放系数、是否触发、候选更新、修正及实际更新的平方范数。投影触发以这里的 projected 为准，旧谱诊断的 filter_triggered 应一直为假。
- `base_energy.jsonl` 每个 PPO 步记录相对 Base 的累计能量。`windows.jsonl` 记录各段净位移能量，5、10、15、20、50 步窗口每 5 步输出，cos_previous 比较相邻不重叠等宽窗口。1 步记录仅有能量。没有足够历史时余弦留空。last3 是 backbone 的子集。
- `stability.csv` 记录 raw 及 PPO 采样、熵、截断、重复后缀、无映射 token 与终止后续写，异常诊断不改变梯度。
- 训练完成要求 800 次有效更新，每 5 步保存一次。检查 completed.json 后还需核对 reload.log 的 RELOAD_PASS 和作业退出码。若触发数为零，单列为未激活。
- `runs/4168622/effect.json` 按 MATH128、AIME60 分开比较 S150、Vanilla S200、L2 S200。每题 4 个固定种子，按题配对 bootstrap 10000 次，种子 42。同时汇总 S181–200 在线指标。Vanilla 延续旧 Adam，L2 的采样与过滤不同，这些历史对照无法单独识别投影的因果效应。
