# A100｜RLVR / DAPO E/H 更新滤波实验包

**版本：2026-12-17（A100 续训专用）**  
**目标：** 在用户的 A100 服务器上，从**持续退化轨迹中实际存在的 checkpoint** 出发，在尽可能保持原生 Vanilla DAPO 训练协议的条件下比较三种简单参数更新干预。

> **已知资源约束：A100 上没有 H200 稳定 B64/B128、H200 自然恢复 B256 的 checkpoint。只有来自持续崩溃/持续退化训练的 checkpoint。本文所有在线分支必须使用 A100 现有实际文件；不假定 A100 有 S150、S200 或完整优化器状态。**
>
> 本包只提供设计、NumPy 数学参考与本地单元核验；**不包含 A100 训练日志、服务器集成代码或真实恢复实验结果。**

## 目录

| 文件 | 用途 |
|---|---|
| `A100_Algorithm_and_Experiment_Plan_ZH.md` | 研究证据、三算法、阶段选择、A100 实验矩阵、评测与判据 |
| `CODEX_A100_IMPLEMENT_ZH.md` | 可直接复制给运行在 A100 工程目录中的 Codex 的完整实施任务 |
| `CHECKPOINT_AND_RUN_CHECKLIST_ZH.md` | 快照盘点、恢复完整性、对照公平性、结果解释清单 |
| `config/a100_experiment_example.yaml` | 仅供项目接线的实验配置示例，不是 verl 原生配置 |
| `schemas/update_metrics_columns.csv` | 逐 optimizer update 的日志字段定义 |
| `update_filters_reference.py` | **CPU NumPy 小矩阵数学 oracle**，三种滤波器、低成本整体缩步诊断及无 GPU 单元核验 |
| `reference_validation.json` | 在本环境中实际运行参考代码生成的核验结果 |
| `MANIFEST.json` | 生成物清单和校验摘要 |

## 第一轮的最小实验（按优先级）

1. **先盘点** A100 的全部 checkpoint：模型、optimizer、scheduler、global step、RNG、rollout/data 状态是否可恢复；确认首次异常发生区间。若只有已经退化的 checkpoint，就把试验目标明确定义为 *rescue / damage containment*（止损/恢复），而非防崩溃。
2. **先完成 Vanilla 完整续训核验**：关闭滤波器同 checkpoint 恢复并走 16–64 次**真实 optimizer update**；检查参数、优化器步数、LR、rollout、数据迭代和可重复性。不要用权重文件 + 新优化器假装完整续训。
3. **三分支同起点**：Vanilla；`spectral_soft`（tau=0.8, alpha=0.5）；`scalar_matched`（本分支当前更新与假设 spectral 输出的 Frobenius 范数匹配）。算法三 `right_direction_budget` 在此之后使用。
   若 A100 FSDP 全局主方向估计无法在合理开销下安全实现，先只做 `vanilla` 与 `uniform_half`（E/H 全量更新乘 0.5）的**诊断性低成本对照**，并明确它不能验证“谱选择性”机制。
4. **先 64–128 次 optimizer update 接入与性能短测**，再按已知首次突变窗口或较短续训阶段延长。保留原训练 schedule，不因短测缩短 LR 日程。
5. 同时观察**参数异常 + 任务指标 + 学习能力**。只有更新集中度下降，没有任务改善，不构成算法成功。

### 运行 NumPy 核验

```bash
python update_filters_reference.py --validation-json reference_validation.json
```

需要 NumPy。`update_filters_reference.py` 内的 `np.linalg.svd` 只用于小矩阵精确对照。**禁止在真实 Qwen3-4B E/H 大矩阵上直接运行 NumPy full SVD。** 生产集成需遵守现有 verl/FSDP 主权重和 sharding 规则。

### 与旧版 H200 包的区别

- **删除**本机 H200 B64/B128/B256 续训和负对照安排；这些数据可作为已有研究背景，但不能假定其 checkpoint 在 A100 可用。
- **撤销**“必选 S150”的假定：由现场实际 checkpoint 清单决定主起点。
- **新增**两类分离协议：可用崩溃前快照时测试 *prevention*，只有退化后快照时测试 *containment/recovery*。
- **新增** optimizer 缺失时的证据降级标准、从严重退化点续训无恢复的解释边界，以及 A100 内存/分片适配检查。
