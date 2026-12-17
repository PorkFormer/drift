# A100 RLVR E/H 更新滤波：在线实验报告模板

> 填写要求：以下所有实验值必须来自 **A100 实际运行**。本包尚未执行在线实验。缺失值写 `NOT_RUN`、`UNKNOWN`，不得照搬旧 H200 结果。

## 1. 主结论（先填证据等级）

- 主问题：主项选择性过滤相对于局部范数匹配缩步，是否有额外稳定性/能力收益？`PENDING`
- 结论等级：`numeric_oracle_only | offline_checkpoint_diagnostics | resume_integrity_verified | online_containment_test | online_prevention_test`
- 若起点是退化后状态：**本实验是止损/恢复，不是预防历史第一次崩溃。**

## 2. 环境与恢复清单

| 项目 | 实测/路径 |
|---|---|
| A100 GPU 型号与卡数/显存 | UNKNOWN |
| 训练仓库 commit / verl 版本 | UNKNOWN |
| 原始训练配置文件及 SHA256 | UNKNOWN |
| 原始同谱系 run | UNKNOWN |
| 可用 checkpoint 一览 | UNKNOWN |
| 本实验起点路径 / step | UNKNOWN |
| `pre_anomaly` / `post_anomaly` / `uncertain` | UNKNOWN |
| Model、optimizer、scheduler、RNG、dataloader、rollout 恢复状态 | UNKNOWN |
| E/H 是否 tied、主权重精度、FSDP 分片 | UNKNOWN |
| 实际真实 optimizer update / PPO step | UNKNOWN |
| 首次历史异常发生区间（证据） | UNKNOWN |

## 3. 配置差异

只允许出现 `filter_kind` 及其必要附加状态、日志输出路径等预先登记变化。列出与原配置 `git diff`、训练命令、GPU 拓扑、环境依赖与 checkpoint resume 参数。

## 4. 接入正确性

| 检查 | Vanilla/no-op | Spectral | Scalar |
|---|---|---|---|
| 完整状态恢复 | NOT_RUN | NOT_RUN | NOT_RUN |
| 真实 update 次数一致 | NOT_RUN | NOT_RUN | NOT_RUN |
| disabled/alpha=0 与 Vanilla 同 batch 对齐 | NOT_RUN | NOT_RUN | NOT_RUN |
| authoritative W 写入正确 | NOT_RUN | NOT_RUN | NOT_RUN |
| actual 与 filtered 误差 | NOT_RUN | NOT_RUN | NOT_RUN |
| SVD 估计残差 | NOT_RUN | NOT_RUN | NOT_RUN |
| 每次 update 新增时间 / 峰值显存 | NOT_RUN | NOT_RUN | NOT_RUN |

## 5. 更新指标与任务指标

分别画候选和真实写入的 `sigma1/E1/Erest/rho/norm` 曲线、触发率、更新保留率、窗口净位移谱。记录每次 update 和窗口指标，不能在图中混为一种统计。

| 指标 | 起点 | Vanilla 终点 | Spectral 终点 | Scalar 终点 |
|---|---|---|---|---|
| MATH128 Pass@1 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| AIME60 Pass@1 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| Actor entropy | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| Reward | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 平均响应长度 / 截断率 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 有效非零 advantage group 比率 | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |
| 累计真实 optimizer update | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |

题级结果另附 CSV/JSONL，标明解码 seed 和 8192 上限，按题配对估计不确定性。

## 6. 失败模式与机制解释

- 若 Vanilla 不再退化：不宣称算法消除了原始崩溃。
- 若只抑制谱指标、任务不改善：只证明局部更新被控制，未证明任务稳定化。
- 若 spectral≈scalar：还未分离谱选择与普通缩步。
- 若起点已退化且学习信号为零：不能据此验证“能否防止崩溃发生”。
- 若短测稳但长测崩：报告可能的累计同向位移，判断是否需要第二轮固定右方向预算。

## 7. 可复核交付路径

代码 commit/diff、原始与改后配置、运行命令、完整 checkpoint 清单、实验 CSV、题级评测、图表、滤波器状态及最终/中间 ckpt 的真实路径。
