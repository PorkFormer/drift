# A100 持续退化轨迹：RLVR / Vanilla DAPO 简单更新滤波算法与续训实验

日期：2026-12-17  
适用对象：用户 A100 服务器上的 **Qwen3-4B-Base + Vanilla DAPO，H=8192** 历史持续退化轨迹；具体硬件卡数、显存、代码提交、模型路径、完整 checkpoint 和训练参数必须由现场盘点。

**项目边界：A100 不具备 H200 稳定 B64/B128 或 H200 自然恢复 B256 的 checkpoint，不能在 A100 上安排这些运行的配对续训。A100 只有来自持续崩溃轨迹的 checkpoint；可能同时包含崩溃前和崩溃后的快照，也可能只有崩溃后的快照。不要在盘点前声称某个 step 一定存在。** 本文仅为实验方案；配套 NumPy 代码只做小矩阵数学核验，尚未接入 A100。

## 1. 核心科学问题与首轮决策

**问题：** 对 E/H（embedding / lm_head，若共享则为同一物理权重）候选更新中异常放大的主奇异分量做局部抑制，能否比相同局部更新范数的整体缩步更有效地减轻 RLVR 持续退化，并保留非主方向学习？

第一轮：同一个 **A100 存在且可恢复的** checkpoint，三分支：

| 分支 | 干预 | 要回答的问题 |
|---|---|---|
| `vanilla` | 完全不改原训练更新 | 当前 A100 续训是否继续退化；排除环境恢复造成的差异 |
| `spectral_soft` | 只削减 E/H 完整候选更新中的第一奇异分量超额幅度 | 主项选择性抑制是否有效 |
| `scalar_matched` | 在自身候选更新上计算 spectral 假设输出的局部范数，再整体缩小 | 收益是否只是 E/H 整体步幅变小 |

`right_direction_budget`（固定右方向累计位移约束）留在第二轮，尤其是出现“单步抑制了、但累计仍退化”时使用。暂不修改 Backbone 反传和优化器内部状态。

## 2. 当前研究证据：不要混淆历史分析和 A100 本机可用资源

已有 Phase IV 持续退化谱系观察（来源：此前的 `Finding1_PhaseIV_Final_Data.zip` 和相关报告；**历史离线分析，不代表当前 A100 服务器上有对应完整 checkpoint**）：

- 持续退化谱系 S150 附近的 *端点自适应候选更新快照* Top-1 能量占比约 34.30%，S200/S250/S300 达约 94.29% / 95.84% / 95.30%。它们不是每次完整参数写入的测量。
- 两个等长窗口 S100→150、S150→200 相比：第一奇异分量能量约增加 **41.47 倍**，其余分量总能量约变为 **0.988 倍**。首次异常是主项相对尾谱的选择性放大。
- 退化模型的历史主位移回退曾改善固定轨迹 NLL，但未观测到开放生成正确率恢复；**回退历史异常方向不等价于修复能力**。
- 历史右奇异方向相对左方向更能捕获后续位移，但初始方向并未完整预测未来异常，因而不应事先冻结崩溃后得到的方向。

作为**跨环境的背景证据**，此前 H200 稳定训练也曾有明显低秩谱结构，说明单凭低秩就判定危险不成立。**H200 数据仅用于提出假设，不能构成本次 A100 实验对照，也不能直接提供完整候选更新的阈值分布。**

重要的观测粒度区别：

\[
U_t=W_{t+1}^{\mathrm{proposed}}-W_t\quad\text{（单次真实 optimizer update）}
\]

\[
\Delta W_{a:b}=W_b-W_a\quad\text{（多个更新累计后的窗口净位移）}
\]

两者的奇异谱和阈值不可混用。历史端点 `adaptive_*` 还与新方案的**完整候选更新（包括 decay）**存在定义差异。`tau=0.8, alpha=0.5` 只是首轮可检验候选，必须实测候选更新触发率和绝对幅度，不能视为已校准安全界。

## 3. A100 checkpoint 的分层选择：决定研究结论能声称什么

现场先列出每个候选 `step → 文件是否存在 → 模型/optimizer/scheduler/RNG/数据及rollout状态 → 数值精度/分片形式 → 保存时的任务、entropy、reward、截断率`。从日志定位首次持续异常/退化窗口，不能仅凭 step 编号判断健康与否。

| 现场发现的情况 | 起点选择 | 允许的实验结论 | **禁止的表述** |
|---|---|---|---|
| **A：同一条持续退化训练中，异常出现前有完整快照** | 最新的完整、尚未出现明显异常的**同谱系早期点**；历史 S150 仅供查验，不预设存在 | 该起点后能否延缓/防止**这一条轨迹**的持续退化；与同点 Vanilla 公平比较 | 把“同谱系崩溃前快照”叫成“独立稳定训练基线” |
| **B：只有明显退化后的完整快照** | 最早可获得且还具备学习信号的退化点；极重度退化点可作附加试验 | 能否止损、减轻进一步漂移、恢复部分任务表现（*containment / recovery*） | 声称“阻止了崩溃发生”或“恢复了先前最佳模型”而无对应证据 |
| **C：只有模型权重，没有对应 optimizer/scheduler/extra** | 先搜同一运行的完整 ckpt；确实没有时，可做各分支**同样重新初始化优化器**的重启对照 | 从退化权重开始、特定新优化器状态下的再训练 | 称其为历史运行的严格续训；同原训练直接比较损失或稳定性 |
| **D：恢复后 Vanilla 在当前环境下不再持续退化** | 仍保留该 Vanilla 结果，必要时检查配置/日志和更接近失稳区间的实际快照 | 当前条件下的能力保持/恢复比较 | 把干预后的稳定归因于“修复了原始崩溃” |

**如果只有严重退化的 S200/S300 一类终点：** 主项限幅只能影响未来更新，无法自动撤销已经发生的有害位移。即使谱异常下降而能力没有恢复，也不能据此判定它在更早起点上没有防崩溃作用；但也不能宣称其已经成功。若需要防崩溃证据，须恢复到真正的崩溃前状态，或从原始初始权重/数据配置重新训练出可比较的早期状态（成本更高，第二阶段再考虑）。

## 4. 统一实现：在优化器提出完整增量之后，修正接受值

令 E/H 逻辑矩阵为 `W`。对一次真实 optimizer step：

\[
U_t=W_{t+1}^{\rm prop}-W_t,\qquad W_{t+1}=W_t+\mathcal F(U_t).
\]

这是**实际优化器提出的完整更新**，包括其内部已处理的 weight decay 和各种预条件化。滤波器只看 `U_t`，不直接操作或要求 AdamW 的 `m/v`。不修改当次 backbone 更新、梯度裁剪、已有 rollout 采样规则。优化器状态仍正常推进一次，不能重复 step。它是 **optimizer-formula-agnostic**，不代表已证明任意优化器下的 RLVR 收敛。

实现强制条件：

1. 必须识别真正的主权重（master/FP32 权重或原训练真实权重），并**在权威存储上写回**，而非只写随后会被覆盖的低精度副本；无 FP32 master 时须明确舍入路径并测 actual delta。
2. tied embedding/head 只处理一次物理矩阵；不共享时需在配置里明确只处理 head，还是分别处理 E/H，不能隐式拼接或两次处理。
3. FSDP 分片不能逐 shard 做 SVD。应基于**全局逻辑矩阵**的分布式 matvec 估计主奇异向量（优先）或受控的暂时全矩阵诊断，避免 A100 显存和通信爆炸。绝不调用真实 E/H 的 NumPy full SVD。
4. `alpha=0`、滤波关闭或不触发时，直接保留原生写入；AMP skip 时不推进滤波状态；rollout 权重同步发生在过滤之后。
5. 每次记录 `candidate / filtered / actual` 三层更新；`actual` 应以真实权重存储的写入差为准，核验差异。估计奇异向量的收敛失败不能静默当成精确结果。

### 算法一：按尾谱能量限制主项——`spectral_soft`

\[
U=\sigma_1uv^\top+R,\qquad E_{\rm rest}=\|R\|_F^2,
\quad \rho=\frac{\sigma_1^2}{\|U\|_F^2}.
\]

\[
 c=\sqrt{\frac{\tau}{1-\tau}E_{\rm rest}},\qquad
 \widetilde\sigma_1=\sigma_1-\alpha\max(0,\sigma_1-c).
\]

\[
\boxed{\widetilde U=U-(\sigma_1-\widetilde\sigma_1)uv^\top}
\]

首轮 `tau=0.8, alpha=0.5, sigma_floor=0`。当相对尾谱的主项超过阈值时仅削减超额幅度。若恰为精确 SVD，除主项外的原始残差 `R` 保持不变；在固定 `R` 条件下，`alpha=1` 是主奇异系数对区间 `[0,c]` 的欧氏投影，`alpha<1` 是原值与投影的插值（近端/投影思想）。不要说它是整个非凸谱集中集合的正交投影。

对固定隐藏表示 `h`，head 直接 logit 改变量满足 `||delta_z||₂<=||tilde_U||₂ ||h||₂`；这描述局部线性映射，**不是整个网络、rollout 或策略 KL 的全局收敛保证**。当 `alpha=0.5` 时输出 `rho` 可以继续高于 `tau`；纯 rank-1 输入时硬限幅且无 floor 可能令更新归零。真实模型须报告**首项绝对量、尾项绝对量、触发率、任务指标**，不能只看 rho。

### 算法二：整体 Frobenius 范数限幅——`scalar_matched`

独立范数投影形式：

\[
\widetilde U=\min\!\left(1,\frac{r}{\|U\|_F}\right)U.
\]

它是到 Frobenius 球 `||V||F<=r` 的最小欧氏改动。第一轮更推荐**局部匹配**：对 `scalar_matched` 分支自身当前 `U` 计算“若执行算法一”的 `F_spec(U)`，然后接受：

\[
\boxed{\widetilde U^{scalar}=\frac{\|F_{spec}(U)\|_F}{\|U\|_F}U}
\]

其中 `U=0` 原样返回；保留所有原始相对谱结构，但整体同比例缩小。比较 `spectral_soft` 是否比单纯减少**相同局部总更新范数**更有利于学习。由于 on-policy 轨迹会分化，不可声称两分支所有步的绝对范数逐步严格相等。两者同样好时，机制结论应先降级为“E/H 更新缩步有效”。

**A100 算力/分片实现受限时的最低成本诊断：** 可以另外使用 `uniform_half`：`U_filtered=0.5 U`。不需要主奇异向量和健康训练的分位数，只能检验 E/H 整体缩步能否止损，不能验证方向选择性，也不能当作 `scalar_matched` 的严格替代。独立标记为 `diagnostic_uniform_scale`，避免和主三分支混淆。

### 算法三：固定右方向累计位移预算——`right_direction_budget`（第二轮）

在**仅使用当前与过去更新**检测到异常后选出固定 unit 右奇异方向 `v`，记录当前权重为 `W_ref`、初始化 `z=0`，给定累计预算 `B`：

\[
z=(W-W_{ref})v,\ a=Uv,\ z'=\operatorname{Proj}_{\|\cdot\|_2\le B}(z+a),
\]

\[
\boxed{\widetilde U=U+(z'-z-a)v^\top}.
\]

这精确解决 `min_V ||V-U||F²/2 s.t. ||z+Vv||₂<=B`，并保留 `U(I-vvᵀ)`。当状态与真实写入一致时可保证固定子空间累计位移 `||z||₂<=B`。**没有保证完整 RLVR 的 Lyapunov 稳定性，更没有保证已损伤权重的恢复。** 如果起点已严重退化，从该点初始化 `z=0` 只是阻止此后沿 `v` 的额外累计，不会回退此前损伤。因此主实验推迟使用它。

## 5. A100 第一轮试验协议

### 5.1 恢复前不做任何算法改动

运行在现有 A100 工程目录的 Codex 先输出 `checkpoint_inventory.csv`：真实路径、时间、step、完整性、代码版本、model/optimizer/extra、精度、sharding、同谱系历史指标。必须先查 `AGENTS.md`、既有恢复脚本及日志；不得触碰其他训练作业或改全局依赖。日志来源优先，缺失值写 `UNKNOWN`，不能补猜。

每一分支恢复完全相同状态：模型、optimizer、scheduler、step、RNG、数据采样/rollout 状态。默认选择**外层 PPO step 边界**。若仅 weights-only，必须把所有比较标记为 `restart_from_weights_only`，且三个分支以相同新 optimizer state 起步，绝不能称 `exact_resume`。

先以**滤波关闭**跑 16–64 次真实 optimizer update，验证能恢复、真实更新计数以及本机 Vanilla 行为。尽可能按恢复精度做一致性试验；若 A100 现场环境版本不同、原运行缺失 sampler/RNG，标记为部分可重复性而非精确重演。

### 5.2 分支和阶段

| 阶段 | 试验条件 | 预算/检查 | 决策门槛 |
|---|---|---|---|
| 0. 环境与恢复 | 盘点完整状态；Vanilla/no-op；共享一个固定 minibatch 作局部比对 | 16–64 **真实 optimizer update**，不混淆 PPO 外层 step | no-op 真正不改结果，过滤写入/恢复机制可信 |
| 1. 接入短测 | Vanilla / spectral_soft / scalar_matched | **各 64–128 optimizer update**（按现场测得换算外层 step） | 无 NaN/AMP/FSDP 故障，实测触发率/时延/显存，actual≈filtered |
| 2A. 有崩溃前快照 | 三分支同起点进入首次失稳窗口，优先覆盖该窗口，若现场出现 S150→S200 才按该范围执行 | 相同真实 update 总数；相同原 scheduler 总日程 | Vanilla 是否继续退化；两算法能否减轻退化并维持数学能力 |
| 2B. 只有退化后快照 | 三分支同点继续 20–50 外层 PPO step **作为候选测试窗**，按原运行步速调整 | 若开始时奖励已饱和为 0，需先确认仍有有效学习组 | 是否止损或恢复；不能称“防止首次崩溃” |
| 3. 延长 | 优胜算法 vs Vanilla，观察是否只是把崩溃推迟 | 再跨一个可比较的窗口 | 任务指标、截断/长度、参数异常持续改善 |
| 4. 机制 | 若单步抑制但同向累积仍在，则加固定右方向预算 | 相同起点/预算，独立报告 | 不变集是否在实际写入中成立、是否保留学习 |

不要盲用“每外层 step 有 16 次 optimizer update”这个历史数字，必须从 A100 现场验证。为了减小混杂因素，**并行度、卡数、batch、PPO mini-batch、rollout.n、8K horizon、补采、reward、长度惩罚、KL、精度、gradient clipping、学习率日程、数据顺序**全部沿用实际 A100 原配置。每分支独立 checkpoint、日志、评测目录，绝不覆盖原 ckpt。

### 5.3 A100 资源约束

A100 相对 H200 显存带宽和可用显存条件可能不同，需以 `nvidia-smi` 和训练配置为准。E/H 逻辑矩阵较大，禁止每次 update 对完整矩阵做 `np.linalg.svd`。实现优先采用全局矩阵-向量积（分布式 power iteration + warm start）估计 Top-1、Frobenius 范数的全局归约，并对估计残差作交叉核验。混合精度可临时在 float32 上计算必要的统计，但不得悄然将原训练模型/optimizer 的训练精度改掉。

若不能以合理开销在**权威主权重的全局逻辑矩阵**上实现单次谱过滤，应先停止**谱机制**在线比较，报告可行性与瓶颈；可以只在明确标记的诊断分支运行 `uniform_half`，不得对每个 FSDP flat shard 过滤后宣称其等价于全局 rank-1。

## 6. 评测、记录和判别规则

所有分支：固定数学评测问题、prompt、解码/判分、生成上限；建议沿用已有 MATH128 + AIME60、每题 4 samples、H_eval=8192。先测起点，之后每 10–25 个 PPO step 或更细的**可比较真实 update 间隔**评测一次。独立评测 RNG，保存每题结果与 sampling seed。小样本波动大，需按题配对统计，不把同题 4 次采样当独立题目。

逐真实 update 记录：`sigma1_proposed, E1_proposed, Erest_proposed, rho_proposed, norm_proposed, sigma1_filtered, rho_filtered, norm_filtered, actual_norm, write_error, trigger, reduction_abs, reduction_frac, estimated_sv_residual, update_walltime_ms`。记录 actor entropy、reward、response length、truncation、有效 advantage group 比率，低频记录窗口 `DeltaW` 的谱、Backbone/Head 更新或位移能量比。若 tied E/H 记一次，切勿重复计数。完整字段见 `schemas/update_metrics_columns.csv`。

**三种典型结论：**

1. **Vanilla 恶化，spectral 改善，而且优于 scalar：**支持对主分量选择性控制的效果，须补充更长续训或种子验证。
2. **spectral 与 scalar 效果接近：**目前只能说局部缩步有帮助，无法声称主谱选择性是关键机制。
3. **谱集中度降低但任务无改善：**说明代理参数被控制，尚不能说稳定性算法有效；若从已严重退化点开始，尤其不能把没有恢复解释成防崩溃机制已被否定。

若当前 A100 Vanilla 不再崩溃，只能报告在新的续训环境条件下的行为，不能声称算法预防了历史崩溃。若模型任务表现稳定但一直停留在退化起点而不学习，也不能算充分成功。

## 7. 第一轮不做的事

- 不使用 H200 训练快照或稳定负对照作 A100 在线配对实验；不为缺失快照伪造占位文件。
- 不根据未来崩溃模型的主奇异向量做早期在线滤波；离线解释性“oracle”分析要和在线算法分开标注。
- 不同时改变 Backbone 梯度、AdamW moments、reward、batch、RL objective 和滤波规则。
- 不假设回退过去的 rank-1 更新一定修复准确率。
- 不把局部矩阵范数约束宣传成全网络 Lyapunov 稳定性或策略收敛证明。

## 8. 支撑理论参考

- 近端算法与投影基础：Parikh & Boyd, *Proximal Algorithms*，https://stanford.edu/~boyd/papers/prox_algs.html
- 谱范数、线性映射 Lipschitz 控制：Miyato et al., *Spectral Normalization for GANs*，https://arxiv.org/abs/1802.05957
- RL 策略信赖域背景（**不是**本文滤波器的现成收敛证明）：Schulman et al., *Trust Region Policy Optimization*，https://proceedings.mlr.press/v37/schulman15.html
- verl checkpoint 说明（实际恢复字段按原服务器提交版本）：https://verl.readthedocs.io/en/latest/advance/checkpoint.html
- PyTorch 可重复性限制：https://docs.pytorch.org/docs/stable/notes/randomness.html

## 9. 实验元数据中的结论等级

`evidence_level` 可取：

- `numeric_oracle_only`：只有 NumPy 小矩阵核验（本包当前状态）。
- `offline_checkpoint_diagnostics`：只有历史端点快照分析。
- `resume_integrity_verified`：本机完整恢复且 no-op 比对通过。
- `online_containment_test`：仅退化后 checkpoint 的配对止损/恢复续训。
- `online_prevention_test`：完整崩溃前 checkpoint 的配对续训，Vanilla 在本机再次出现退化。

这个标注应进入报告摘要，避免将模型和优化器状态缺失、训练起点不同、环境不同的实验混为一谈。
