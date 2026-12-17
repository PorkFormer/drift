# Codex 任务：在 A100 服务器实现 RLVR 持续退化续训滤波器

> 将本文作为 **任务提示词**提供给运行在 A100 原训练工程目录中的 Codex。用户 A100 服务器**没有 H200 B64/B128 稳定训练，也没有 H200 B256 恢复训练的 checkpoint**；仅有来自一条或多条持续崩溃/退化训练的 checkpoint。禁止假定某个 step 的 checkpoint 存在；禁止在本机安排 H200 快照负对照或其恢复。当前包只完成 NumPy 参考数学核验，所有服务器训练结果待实际运行后再报告。

## 总目标

在**现有 A100 原版 Qwen3-4B-Base + Vanilla DAPO（H=8192）工程**中实现 `vanilla`、`spectral_soft`、`scalar_matched` 三种分支，保持原训练机制和 optimizer state，做公平的同 checkpoint 续训对比。第二阶段再实现 `right_direction_budget`。先阅读同包 `README.md`、`A100_Algorithm_and_Experiment_Plan_ZH.md`、`CHECKPOINT_AND_RUN_CHECKLIST_ZH.md` 和 `update_filters_reference.py`。

### A. 首先报告现场事实，不要自行假设

1. 读取项目 `AGENTS.md`、原训练启动脚本、config、verl 版本/commit、checkpoint save/load 代码、FSDP/optimizer 配置、机器 GPU 数/显存/占用。**不得使用用户未授权 GPU；不得停止他人的训练、覆盖旧 checkpoint 或修改共享环境。**
2. 输出 `checkpoint_inventory.csv`：真实路径、实际 step、是否包含 model/optimizer/scheduler/extra、RNG 和 data/rollout state（若有）、状态分片和精度、是否属于同一持续退化 run。找不到的信息写 `UNKNOWN`。
3. 用现有日志/评测对照历史退化曲线标注 `pre_anomaly`、`post_anomaly`、`uncertain`，**不要因 step 较早就自动判定健康**。如果现场有崩溃前完整 snapshot，则使用最新一个作为 `prevention` 实验起点；若只有崩溃后完整 snapshot，则使用可学习的最早退化点作为 `containment/recovery` 起点。终末严重退化点不能默认恢复能力。
4. 检查能否完整恢复模型、optimizer state、scheduler、global optimizer update 计数、RNG、数据/rollout 状态。若缺 optimizer state，先查历史运行目录；若确认找不到，仅允许做三分支**同样新 optimizer state**的 `weights_only_restart`，并在配置和报告中禁止称原样续训。
5. 不改变原实验训练超参、学习率总日程、PPO mini-batch、rollout.n、补采、奖励、截断策略、精度、全局梯度裁剪、并行卡数和文件版本。历史每个外层 step 约 16 个 optimizer update 的数字必须由服务器实际日志重新核验。

**第一份交付：** checkpoint 清单、原 config hash/commit、主起点和选择理由、证据等级、完整状态缺口、可用 GPU 和 ETA 之外的实际资源风险（无需给出未来运行时长承诺）。未完成此步不得启动正式分支。

### B. 实现一个只处理真实候选参数增量的 post-optimizer adapter

针对 E/H 的**同一个全局逻辑参数矩阵**：在原优化器执行一次后得到完整候选 `U=W_proposed-W_before`（包含实际 decay），计算 `U_filtered` 并把实际接受的参数设置为 `W_before+U_filtered`。实现应**真正写回权威模型/optimizer 所用的参数存储**，且不额外推进 optimizer、scheduler 或 AMP scaler。共享 E/H 物理参数只过滤一次；不共享时须显式声明所选层。不要先修改梯度再声称这等价于完整候选参数滤波。

必须先定位是否有 FP32 master weight、BF16 param 副本、FSDP flat parameter 分片及其相互同步路径。候选和真实写入都要按权威存储核验。若权威存储只有 BF16，应报告有限精度下无法直接保证的投影误差，不得悄悄改训练 dtype。AMP optimizer step 被跳过时过滤器状态也不推进。必须在 rollout 权重同步前完成过滤。

**禁止：** 针对 FSDP 单个 shard 分别执行 SVD 并冒充全局 top-1；在完整 151936×hidden 矩阵上每步用 `np.linalg.svd`；每次 update 制造多份全量模型权重副本；模型权重从 master 同步覆盖后才补写过滤。

### C. 三种数学规则

`U`：当前**完整候选参数增量**的全局逻辑 E/H 矩阵。数值参考见 `update_filters_reference.py`，它是 CPU oracle，不能直接用于 4B 训练矩阵。

**1. `spectral_soft`，首轮冻结 `tau=0.8, alpha=0.5, sigma_floor=0`**

```text
Top-1 global singular triplet of U: (sigma, u, v)
Erest = max(0, ||U||_F^2 - sigma^2)   # 大 rho 时核对残差消减误差
cap = max(sigma_floor, sqrt(tau/(1-tau) * Erest))
reduction = alpha * max(0, sigma - cap)
U_filtered = U - reduction * outer(u, v)
```

若估计误差不受控，报告残差并**fail closed**（诊断后停止该分支），不能假装谱条件已精确满足。未触发时保持原生写入。`alpha=0.5` 不保证输出 rho ≤ 0.8。暂不加入 AdamW `m/v` 规则、backbone 梯度投影、EMA 多重阈值。

**2. `scalar_matched`**

```text
U_target = spectral_soft(U)             # 仅在本分支当前 U 上计算假设效果
if ||U||_F == 0: U_filtered = U
else: U_filtered = U * (||U_target||_F / ||U||_F)
```

这是**同一候选上的局部范数匹配**，不是两个已分化 RL 训练分支在相同步时全程等范数。

**3. `right_direction_budget`：第二阶段**

```text
# 由过去/当前更新因果检测异常后，固定 v, W_ref, budget B
z = (W_current-W_ref) @ v       # v 归一化，z 按实际写入校验
q = U @ v
z_next = project_l2_ball(z+q, B)
U_filtered = U + outer(z_next-z-q, v)
```

只保证 `||z||≤B`（有限精度下带容差），不能叫 RLVR Lyapunov 收敛；如果只有崩溃后的起点，`W_ref` 就是退化状态，算法本身不恢复崩溃前能力。不得读取未来崩溃 checkpoint 的奇异方向定义在线控制器。

**可选极低开销诊断 `uniform_half`：** `U_filtered=0.5*U`，只检验整体 E/H 缩步。若 A100 无法完成可接受的全局主方向估计，可在明确区分证据等级的情况下优先运行 `vanilla` 与 `uniform_half`；不可把它伪装为 `spectral_soft` 或 `scalar_matched`，也不可据此宣称选择性谱机制成立。

### D. A100 分布式数值与单元检查

1. 对照 NumPy oracle 进行小矩阵 PyTorch 测试：残差尾谱保留、软限幅只减少过量主项、`scalar_matched` 范数、`right_direction_budget` 约束与正交保持、零更新、禁用时 identity、纯 rank-1 极端、tied param 不重复过滤。
2. 利用全局逻辑 E/H 矩阵的分布式 matvec + warm-start power iteration 估计 `sigma,u,v`，使用单独 RNG，不消耗训练随机流；抽查收敛/残差，适时用较高精度对比。不能把各 shard 独立的 top-1 当作全局 top-1。
3. **逐步验证 no-op**：`enabled=False`、`alpha=0`、无触发时，和完全不装过滤器的原始训练进行同固定 batch 数值对齐；检查 optimizer state、step counter、LR scheduler、AMP step skip、rollout 同步均只更新一次。随后用同初始 minibatch 做 dose/过滤层写入核对；固定 minibatch 只用于机制，不充当正式 on-policy 训练。
4. 记录 `proposed/filtered/actual` 差异，防止 FP32/BF16 权重误写或重复应用。峰值显存、每次更新额外耗时、集合通信开销必须实测；若太昂贵则停在技术验证阶段报告瓶颈。
5. 每个分支单独存 `filter_config`、`filter_state`（若有）、`resume_source`、代码 commit、随机种子、真实 optimizer update 编号与原始评测脚本版本。

### E. 续训矩阵（只用 A100 真实存在的 checkpoint）

先做单机 no-op 的 16–64 次 optimizer update，再对三个分支各做 64–128 次真实 optimizer update 检查。保持同起点、同真实 update 数、同原 scheduler 总日程。最后按 checkpoint 场景推进：

- **如果有 pre-anomaly 完整点：** 让三个分支覆盖原始崩溃首次发生的窗口（比如只有实际存在 S150 才使用 S150→S200 的例子），每个分支自采样 rollout。同硬件、同恢复状态，报告 Vanilla 在当前条件下是否再次出现异常。
- **如果只有 post-anomaly 完整点：** 从最早可用退化点开始，先做 20–50 PPO 外层 step 的配对止损/恢复比较，观察是否仍有有效 advantage group；只称 `containment/recovery`。不能把抑制后续 delta 当作恢复历史能力。
- **如果只有 weights-only：** 三分支必须都以相同的新 optimizer state 起步，并明确为 `restart`，不能声称完全复现历史轨迹。

延长只选择主效应最清楚的算法与 Vanilla；第二阶段才考虑累计方向预算/更早起点/额外种子，不做整套超参网格。A100 上**没有** H200 的稳定、自然恢复 checkpoint，不能在实验脚本中写入依赖它们的路径。

### F. 评测与结果交付

建议固定已有 MATH128 / AIME60，4 samples/题，8192 token 上限，评测使用独立随机流；起点和每 10–25 PPO 外层 step 同协议评测。保存题级输出、Pass@1、reward、entropy、平均长度、截断率、有效回答率与有效非零优势组比例；每次真实 optimizer update 写 `schemas/update_metrics_columns.csv` 列定义对应记录。

中文报告必须明确回答：

1. 实际存在的是哪个 A100 checkpoint，是否真恢复了 optimizer/scheduler/RNG 等完整状态？
2. A100 Vanilla 续训在本机是否再次继续退化？模型是崩溃前干预还是崩溃后止损？
3. `spectral_soft` 是否**实际**写入了主项抑制；任务指标是否改善，是否优于 `scalar_matched`？
4. 算法是否保留尾谱学习，以及是否出现“训练不崩但也没有学习”的情况？
5. 所得结论的证据等级是什么、有什么无法比较的数据？

**交付：** 代码 diff、运行配置和 hash、checkpoint 清单与恢复完整性、数值测试、CSV / 题级评测、显存/耗时、中文实验报告。依次标注 `已编写`、`已完成单元核验`、`已完成 A100 接入`、`已完成 A100 在线续训`，不能混淆。若现场无法恢复完整状态或实现全局谱估计，直接报告阻碍，不伪造结果。
