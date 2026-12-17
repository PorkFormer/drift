# E/H 候选增量滤波技术核验 · 2026-12-17

## gsn20 八卡实测结果

**TESTED**　2026-12-17 在 8×A800-SXM4-80GB 上用真实 Qwen3-4B 和原 A100 S150 训练态执行。五个作业共完成 336 次 AdamW 更新，均无跳步、无写回误差。三组的 288 次谱估计全部收敛。两处理组 192 次候选均未达到 τ=0.8，实际干预为零。不能用组间分数差异判断滤波收益。

| 作业及证据 | 范围 | Adam 计数 | 主项能量占比范围 | 检查耗时 p50 / p95（ms） |
|---|---|---|---|---|
| [4108318 禁用滤波](evidence/gsn20/4108318/) | S150→152 | 2400→2432 | 未估计 | 3.76 / 3.80 |
| [4108339 独立进程重载](evidence/gsn20/4108339/) | S152→153 | 2432→2448 | 未估计 | 3.75 / 3.78 |
| [4108548 Vanilla](evidence/gsn20/4108548/) | S150→156 | 2400→2496 | 0.3051–0.5535 | 6.22 / 6.93 |
| [4108549 Spectral Soft](evidence/gsn20/4108549/) | S150→156 | 2400→2496 | 0.2994–0.5667 | 6.22 / 6.95 |
| [4108550 Scalar Matched](evidence/gsn20/4108550/) | S150→156 | 2400→2496 | 0.3040–0.5979 | 6.20 / 6.95 |

- 三组分别从同一 S150 启动，保留 300 步调度。每组 96 次更新，幂迭代 p50/p95 均为 3/4 轮。表中时间取 rank 0 的 filter_ms，含增量计算、通信及写回校验。单步主项为近似估计。每个作业目录的 update_summary.json 含通信、峰值显存和计数，update_metrics.csv 保留逐次结果。
- S150 和新进程 S152 均通过八个 rank 的 37 组 Adam 状态、scheduler、CPU/CUDA/NumPy/Python RNG、绑权及 FP32 主参数检查。真实首批游标分别为 109056→109312 和 110592→110848。逐步核对 vLLM 策略版本发布以及 TP 分片的 E/H 内容。各终点均保留原生模型、优化器、extra、滤波状态、data.pt 与 HF 导出。仅 S152 已在本轮独立重载。维持 partial_resume，初始验证和采样序列可能随进程变化。
- [4109387 八卡 FSDP/NCCL 小模型](evidence/gsn20/4109387/) 在隔离副本中把 fsdp.py 的设备数断言和 a100_inside.sh 的 torchrun 进程数从 2 改为 8。两处理组均在构造输入上触发，原生导出、跳步、失败时停止、新进程重载与下一次更新对照通过。
- [调度记录](evidence/gsn20/sacct.psv) 包含首次启动失败的 4108288。共享缓存中 Triton 找不到编译产物，改回节点本地缓存后 6 个测试作业均成功。五个真实模型作业共用[实现清单](evidence/gsn20/manifest.sha256)，基于 5d51f62 加本次硬件判断和缓存路径修改。原始日志及快照位于 runs/作业号.out 和 runs/作业号/checkpoints/。
- **NOT_RUN**　8×A100 同硬件验收、真实模型触发后的非零滤波写回、S200 及后续正式长训和完整独立数学评测。短测仅覆盖异常窗口前的 S150→156。

## Issue #1 初次修复与验收（八卡测试前）

已复核 [正文](https://github.com/PorkFormer/drift/issues/1) 及三条评论。基线为 `6168dc3`，修复提交为 `e4b0dfc471ffe128593fbb39029ed68537c68f59`。下表的 `FIXED` 表示代码已修改，`TESTED` 只覆盖列明的操作，`NOT_RUN` 表示尚未执行。所有新作业在 gn85 上只申请 CPU。原配置哈希与下文记录一致，冻结版 verl 仅在作业副本中修改。没有写入历史 checkpoint、数据或日志，也没有加入 H200 依赖。

| 项目 | FIXED | TESTED | NOT_RUN |
|---|---|---|---|
| [P0-1 评测来源](https://github.com/PorkFormer/drift/issues/1#issuecomment-7794029650) | 限定同谱系输入，缺权重时用冻结 verl 合并到作业目录。核对索引、键、形状、dtype、绑权与原生分片。评测与比较校验来源回执 | 4107733 从真实 S150 合并、加载并评分。4107745 直接加载原始 FP32 导出并评分。4107754 拒绝错误分片索引、缺键、错误 dtype、路径与回执混用 | 全量 MATH128/AIME60 四种子 vLLM 评测 |
| [P0-2 近简并谱](https://github.com/PorkFormer/drift/issues/1#issuecomment-7794032711) | Vanilla 保留有效候选。两个处理组未收敛时停止。另记非有限、正常未触发和已过滤 | 4107731 复现旧故障。4107754 验证三组策略、精确 SVD 小矩阵对照与三进程 Gloo。4107755 注入两次处理组失败 | 在线候选未收敛率 |
| [P1-1 恢复](https://github.com/PorkFormer/drift/issues/1#issuecomment-7794033310) | 原生 load 后对照 Adam 状态、scheduler、RNG、FP32 分片和计数。验证首批游标。新增独立 restore 阶段及短测 vLLM TP 分片校验 | 4107754 真实 data.pt 加虚拟样本索引，模拟 TP 错位及解绑。4107755 两进程 CPU FSDP 小模型保存、新进程重载、再更新 | 真实 S150 八卡训练态恢复、保存再加载、CUDA RNG 与 vLLM 实例同步。本轮无可用两卡，NCCL 未复测 |
| P1-2 干预口径 | 单步估计、残差、有效性、削减量、实际写回、策略指标分列 | 4107754 合并 16 个更新和外层指标，校验状态、拒绝缺步。4107755 逐值比较原生 AdamW、Backbone 与热启动 | 真实候选分布标定及策略效果 |
| P1-3 耗时及时间协议 | 输出计数和 p50/p95，固定 300 步 schedule，支持 S200、S250、S300 终点 | 4107754 三分支配置、阶段门槛、汇总与真实尺寸合成矩阵 | 8×A100 短测、长训、真实显存及吞吐 |

### 两个 P0 的实证

- **S150 实际已有完整 HF 导出。** 原配置包含 `hf_model`，原文件为 16,089,918,232 字节、398 个 FP32 键，共享 E/H 不单存 head。基线的问题是缺少证明目录完整且同源的检查。强制合并走 `verl.model_merger merge --backend fsdp`，对 8 个 rank 的每个张量切片按目标 dtype 转换后逐值比较，另核对原生 tied head。见 [权重及哈希](evidence/issue1/4107733-weights.json) 和 [独立推理结果](evidence/issue1/4107733-smoke.json)。题号 1003 贪心生成 16 token 后没有最终答案，verifier 返回 `[INVALID]`、−1，证明打分器可调用，无法据此估计正确率。[原有 HF 导出回执](evidence/issue1/4107745-weights.json) 与合并作业的 8 份原生分片哈希相同，两个作业的面板哈希、[单题输出](evidence/issue1/4107745-smoke.json) 和评分均一致。仅完整评测写 evaluation.json。
- **近简并输入**采用 float64 的 diag(1, 0.99, 0.001)，更新号 2401。旧版三组均在第 64 轮抛异常，残差 0.0050400803619510826。新版 Vanilla 返回原对象，保留上次有效方向，记录 `spectral_nonconvergence` 和无效估计。两处理组固定 64 轮、容差 1e−4，不重试，失败时保留 [failure.jsonl](evidence/issue1/failure.jsonl) 并停止。小模型故障注入将上限单独设为 1。AdamW 已执行，失败进程不能用于后续训练。真正的非有限候选在三组均停止。

### 恢复、口径与复核命令

- [两进程回执](evidence/issue1/restore_ranks.json) 的 E/H 分片长度为 127 和 121，共 31×8。新进程恢复后下一步 LR 为 0.00485，模型、优化器、调度器与热启动向量逐值匹配连续执行。[S150 游标](evidence/issue1/restore_data.json) 为 109056→109312。该测试没有读取真实训练样本。历史 vLLM 采样状态和工作树哈希缺失，保留 `partial_resume`。
- 单步量取 AdamW 后与更新前的差，`sigma1` 是近似奇异对的系数，残差小不保证取得全局主项。窗口累计量应另取 W_end−W_start 再做谱分析，不能累加单步主值。τ=0.8、α=0.5 为探索设定。loss、reward、entropy 和截断率按外层步去重。触发率分母为接受的更新数，跳步与失败另计。
- [真实尺寸 CPU 合成测试](evidence/issue1/update_summary.json) 在三进程 Gloo 上重复 5 次相同的 151936×2560 秩一输入。rank 0 每次 3 轮、9 次归约，过滤函数 p50/p95 为 2376.0/2407.7 ms，归约耗时为 414.4/551.5 ms，已包含在函数用时内。该测试没有 AdamW、写回或 GPU。训练记录另含更新前后计数、实际写回误差与进程显存峰值。
- 在仓库根目录按 [运行手册](README.md) 执行 `CPU_PARTITION=gpu5 bash scripts/a100_submit.sh cpu`、`CPU_PARTITION=gpu5 bash scripts/a100_submit.sh fsdp-cpu` 和两条 `eval-smoke` 命令。原始输出在 `runs/<jobid>.out` 和 `runs/<jobid>/`。基线复现脚本仅供 6168dc3 隔离副本的容器内 CPU 作业使用。合并作业使用开发中的副本，随后整理了格式及历史路径判断。最终 CPU 与 FSDP 作业的 [清单](evidence/issue1/manifest.sha256) 已与修复提交逐文件核对。
- [调度记录](evidence/issue1/sacct.psv) · [基线](evidence/issue1/baseline.log) · [CPU 和 Gloo](evidence/issue1/4107754.log) · [FSDP 重载](evidence/issue1/4107755.log) · [小模型逐次更新](evidence/issue1/updates.jsonl)
- 后续手动顺序为 S150→S152 禁用滤波，独立进程 S152→S153，三组从 S150 各自跑到 S156，再按相同设置对照至 S200、S250、S300。没有新环境下 Vanilla 再退化的证据，不能判定算法防止了崩溃。

## 基线 6168dc3 的历史记录

以下 GPU 结果及旧清单仅对应修复前版本。

**结论**　已编写原生 verl 接入，已完成小矩阵、分布式和两卡小模型机制核验。真实 Qwen3-4B 的八卡 A100 接入验证、在线续训与数学能力评测均为 `NOT_RUN`。历史证据等级为 `offline_checkpoint_diagnostics`，恢复完整性保守记为 `partial_resume`。

## 现场证据

- [六个 checkpoint 的清单](evidence/checkpoint_inventory.csv) 由 CPU 作业 4107555 生成。原作业 4027247 使用 G768，4037340 从前者 S100 改用 G256，两个作业保留 B256、mini-batch 16、rollout.n 8 和 H8192。第一轮采用后者的配置。48 个 rank 文件组均有 FP32 模型存储、Adam moments、scheduler、CPU/CUDA/NumPy/Python RNG 和相应外层步的 data.pt。每 rank 的 37 个 Adam 状态计数一致。
- 候选起点为 `qwen3_4b_vanilla_dapo_8k_gsn1_s300_g256_from100/checkpoints/global_step_150`。实测 Adam step 2400，scheduler last_epoch 150，samples_yielded 109056。S200 为 3200 次更新。两个快照之间平均每步 16 次，训练时另按每次真实更新核对。FSDP 分片可加载性和独立 vLLM 采样状态在该起点尚未实证。
- 本轨迹回顾标记采用首次连续五步保留样本截断率均 ≥10% 的起始步。S160 为 3.17%，S161 为 28.81%，S170 为 33.98%，S200 为 29.54%。同期 entropy 从 S160 的 0.821 上升至 S170 的 1.956。S150 是异常窗口前最近快照。此标记仅用于历史分层。训练期 math_dapo 验证准确率在 S170 仍为 26.77%，到 S290 降至 10.31%，两种变化并不同步。
- 原作业脚本指向 `h100-training-plots`，当前版本 verl 0.8.0.dev，冻结 commit `b3758a2e6023c3ecadfdf8c628dae94121920b18`。历史日志缺少当时工作树的独立哈希，原始 commit 保留 UNKNOWN。原 train.yaml 的 SHA-256 为 `8f924121265c7939514f46ada156d33ca0b31db58fd2bd418dd0a03381b907de`，实际 resolved.yaml 为 `c0a144649a6accc628abd06d36f283bf1d1e5d4dc7aa973457ef543fa281e32f`。

## 数值与机制

作业 4107622 完成 7 个单元和接入测试、三进程 Gloo 对照及原冻结面板构建。包含旋转尾谱、零更新、纯秩一、方向切换、累计预算、不可收敛停止、跨行分片和空分片。通过原配置验证函数，检查了不同阶段的停止步、前置回执拒绝、逐步 CSV 合并及配对 bootstrap。面板共 188 题，每题四个种子。未对题目生成回答。

作业 4107629 在 gsn12 上使用 2×NVIDIA A800-SXM4-80GB、torch 2.10.0+cu129、NCCL。小模型为 31×8 绑权矩阵和额外未干预参数，使用 FP32 AdamW、BF16 前向与全局裁剪。下表取固定输入的首次更新，使用同一份候选增量。

| 指标 | spectral_soft | scalar_matched |
|---|---:|---:|
| 候选 Frobenius 范数 | 0.07872665 | 0.07872665 |
| 目标范数 | 0.040111399 | 0.040111401 |
| 实际写入范数 | 0.040111384 | 0.040111346 |
| 写入误差 | 4.21e−7 | 4.30e−7 |
| 估计主项削减量 | 0.03861863 | 0.03861353 |
| 过滤后估计 ρ | 0.999657 | 0.999911 |
| 过滤及写回校验 ms | 3.443 | 3.394 |
| 集合通信 ms | 1.489 | 1.647 |
| AdamW 与适配器合计 ms | 4.309 | 4.269 |
| 进程峰值 MiB | 16.270 | 16.270 |

两者相对残差均为 5.29e−8。每次 13 个归约，rank 0 归约输入总量 532 字节。计时为 rank 0 的单次观测，通信耗时包含于对应阶段，显存为 PyTorch 累计分配峰值。这些值不能用于估算 151936×2560 真实模型的性能。极端秩一附近的输入在软限幅后仍可高于 0.8。

对照组逐值核验模型、优化器及 scheduler。禁用、α=0、未触发和 Vanilla 均与原生 AdamW 一致。触发时两个算法分别对照 NumPy，未干预权重和 moments 不变。额外注入非有限梯度检查普通跳步和 AMP 跳步。原生 get_per_tensor_param 导出的两个绑权名称都读到了已接受值。新进程加载模型、AdamW、scheduler、RNG 和滤波状态后，下一次更新的权重、优化器状态、scheduler 和热启动向量与连续运行逐值一致。实际 vLLM 副本加载尚未验证。

## 重载复核与边界

4107629 复核时发现 optimizer.load_state_dict 替换参数组后，旧日志引用导致重载后第二次更新记录了初始 LR 0.005。实际 optimizer 使用 0.00485。已改为每次从当前参数组取值。最终 CPU 作业 4107632 和 GPU 作业 4107633 均通过新增的恢复 LR 断言和全新进程逐值对照。GPU 测试走原生 verl 保存和加载包装器。CPU 保存绕过了会强制往 GPU 移动权重的包装器，直接调用同一 checkpoint manager。注入无穷梯度产生的告警是跳步用例预期行为。

- [最终 GPU 日志](evidence/gpu-4107633.log) · [最终逐更新记录](evidence/gpu-4107633.jsonl) · [表格来源](evidence/gpu-4107629.jsonl)
- [CPU 测试](evidence/cpu-4107622.log) · [CPU 重载记录](evidence/cpu-4107632.jsonl) · [成功作业调度记录](evidence/sacct.psv) · [实现和协议校验和](evidence/manifest.sha256)

小模型日志含多次从同一初始值开始的对照，顺序为禁用、α=0、Vanilla、局部匹配、谱滤波、非有限跳步、连续第二步、AMP 跳步、未触发及新进程第二步。重复的 update 编号属于不同测试用例。运行目录保留原始证据。历史目录与训练工程保持不变。

尚无证据判断 S150 续训时 Vanilla 是否复现退化、控制主项能否保持任务学习，或谱滤波能否胜过局部等范数缩步。大模型的谱估计收敛率、通信成本、实际显存、rollout 采样序列与验证效果均待原拓扑实测。没有开展 H200 对照、权重重启或第二阶段在线干预。
