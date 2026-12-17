# NumPy 数学参考核验结果（A100 方案）

**当前状态：仅 CPU 小矩阵数学核验成功；未接入 A100，也未运行任何 RLVR 续训。**

执行命令：`python update_filters_reference.py --validation-json reference_validation.json`

| 核验 | 结果 | 关键观测 |
|---|---|---|
| `rotated_tail_preserved` | PASS | residual_error_fro=2.13808e-15 |
| `soft_clip_does_not_guarantee_ratio_bound` | PASS | target_tau=0.8, raw_ratio=0.987654, soft_ratio=0.967684 |
| `pure_rank_one_floor_behavior` | PASS | hard_no_floor_norm=0, hard_with_floor_norm=0.75, with_floor_top_ratio=1 |
| `matched_norm_and_frobenius_cap` | PASS | matched_norm_error=0, uniform_scale=0.725748, capped_norm=2 |
| `cheap_uniform_half_diagnostic` | PASS | scale=0.5, norm_ratio=0.5 |
| `fixed_right_direction_cumulative_bound` | PASS | steps=12, budget=0.7, max_state_norm=0.7 |
| `disabled_and_inactive_filters_are_identity` | PASS |  |

- NumPy: `2.3.5`；浮点类型：`float64`；seed：`20261217`。
- 精确全 SVD 仅在小矩阵上使用。生产 A100/FSDP 需要额外验收：主权重写入、全局奇异向量、分片一致性、真实 optimizer state 和在线任务指标。
- 单元核验**不**意味着算法已稳定了任何 A100 训练，也不说明崩溃后模型能力能够恢复。
