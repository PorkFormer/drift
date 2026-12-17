# A100 checkpoint 盘点与续训实验检查清单

本清单专门针对**A100 只有持续退化训练 checkpoint、没有 H200 稳定/恢复型 checkpoint**这一事实。以下方框是现场待检查的事项；本包没有访问 A100，也没有代填任何实际路径。

## 1. 现场状态

- [ ] 记录 GPU 型号、卡数、显存及当前可用卡、驱动/CUDA、Python/Torch/verl 版本、训练仓库 commit。
- [ ] 从**真实路径**枚举 A100 checkpoint（包含 step、保存时刻、run id、文件格式/分片方案）。
- [ ] 逐一检查模型参数是否可加载；optimizer state 是否存在；scheduler/step/RNG/采样数据位置是否可恢复。
- [ ] 查清 tokenizer/chat template、E/H tied 状态、E/H 精确矩阵形状、是否存在 FP32 master 参数。
- [ ] 核对原 A100 的 rollout.n、train batch、PPO minibatch、更新次数、8K horizon、KL、reward、过长过滤、生成补采和随机种子。
- [ ] 从历史日志识别首次异常或持续崩溃窗口；标注每个已有 checkpoint 是崩溃前、崩溃后还是不确定。

## 2. 实验研究问题分类

- [ ] `prevention`：确有崩溃前、状态完整的 A100 同谱系 checkpoint。
- [ ] `containment/recovery`：仅有崩溃后的 A100 完整 checkpoint；只能测试阻止后续恶化与能力恢复。
- [ ] `weights_only_restart`：没有旧 optimizer state；每分支统一新 optimizer，从权重重启，**不称历史精确续训**。
- [ ] 如崩溃后起点已无法得到非零优势组，先记录有效学习信号，避免给“无学习机会”的续训做强结论。

## 3. 全部续训分支的公平性

- [ ] 同一实际存在的恢复快照、相同的原训练配置、相同的当前 A100 代码与 GPU 拓扑。
- [ ] 同原 LR 总日程（短实验仍按原 global step）；不通过重设学习率来制造恢复。
- [ ] 恢复 optimizer/scheduler/RNG 等尽可能完整；缺失项在报告中列出。
- [ ] 原 Vanilla/no-op 分支先恢复并试跑，确认真实 optimizer update 计数。
- [ ] `spectral_soft` 和 `scalar_matched` 对照使用相同 `tau/alpha`，只有过滤方式不同。
- [ ] 各分支有不同输出目录且不覆盖原始 checkpoint。
- [ ] 后续 rollout 为各自自采样；固定 batch replay 只用于机制测试。

## 4. 数值与工程正确性

- [ ] 如果 E/H 共享权重，仅一次物理写入；不同权重时写清实际干预对象。
- [ ] 滤波对象是原 optimizer 的**完整候选参数增量**，不能误写成 adaptive-only。
- [ ] 使用 FSDP 全局逻辑矩阵估计 top-1，绝不在 flat shard 上独立过滤并误称全局谱。
- [ ] FP32 master / BF16 副本写入顺序正确；`proposed-filtered-actual` 测量一致。
- [ ] 无触发、关闭、alpha=0 时保留原生写入；AMP skipped step 时滤波状态不推进。
- [ ] 正式阶段验证近似奇异对残差、尾谱保留及额外显存/时延。
- [ ] 第二阶段固定方向预算中 `z` 按真实写入维护，并保存该状态供后续续训。

## 5. 任务性能解释

- [ ] 起点评测、后续统一 MATH128 / AIME60、4 samples、8192 token，题级保存。
- [ ] 同时比较 reward、entropy、response length、truncation、有效优势组比例以及任务指标。
- [ ] 指标改善需要和**同 checkpoint Vanilla** 比较；先确认 Vanilla 当前是否仍恶化。
- [ ] 不把 `rho` 或参数范数下降本身当成模型能力恢复。
- [ ] 若起点已退化，只有后续收敛较稳而无能力恢复，结论应是“止损可能有效，但未证实修复”。
- [ ] 保留长窗口，排查仅推迟崩溃的情况；统计不确定性按题配对。

## 6. 提交报告时不可缺少的字段

`run_id, code_commit, source_checkpoint_path, source_checkpoint_step, checkpoint_stage, resume_integrity, evidence_level, GPU_topology, optimizer_update_count, unchanged_train_config_hash, filter_kind, filter_tau, filter_alpha, initial_eval, final_eval, per_update_metrics_path, per_problem_eval_path, filter_state_path`。

没有实际数据时写 `UNKNOWN` 或 `NOT_RUN`，不得填写估计的数值结果。
