# drift

[Qwen3-4B DAPO 七种约束的公式、代码、配置和实验结果](a100/constraints/README.md)

离线分析同一条 Qwen3 训练轨迹上的参数净位移与功能损伤。P 是较早的健康 checkpoint，G 是用于干预的健康端点，D 是待检验的退化端点。固定面板上的 D−G 及其题级配对区间用于判断是否出现功能退化。

## 输入与环境

当前完整流程适用于共享 Embedding / LM Head 的 Qwen3 causal LM。每个 checkpoint 使用 Hugging Face safetensors 导出，包含配置、tokenizer 与 chat template。位移分析按导出精度读入，FP32 相减、FP64 累加。推理采用 BF16、vLLM TP=1。环境版本见 [requirements.txt](requirements.txt)。

复制配置，填写 Base、同轨迹各 checkpoint、三个 parquet 和独立输出目录。相对路径从配置文件所在目录解析。每条轨迹和每种评测协议使用单独的输出目录，重跑同一配置可复用已保存的生成。

```bash
cp experiment.example.yaml experiment_config.yaml
export DRIFT_CONFIG="$PWD/experiment_config.yaml"
```

## 数据集与评测方法

| 数据集 | 在本研究中的用途 | 数据文件 |
|---|---|---|
| DAPO-Math-17K | B256 原始 RL 训练；Phase II 直接读取已有 checkpoint | [训练 parquet](https://huggingface.co/datasets/Ottoman6324/rlvr/blob/main/dapo_math_17k_train.parquet) |
| MATH500 | 固定种子 42 从 500 题抽 128 题，形成 MATH128 | [评测 parquet](https://huggingface.co/datasets/Ottoman6324/rlvr/blob/main/math-500-verl.parquet) · [上游题库](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be) |
| AIME 2024 | 训练期验证与离线评测；按 prompt 去重并核对参考答案，共 30 题 | [评测 parquet](https://huggingface.co/datasets/Ottoman6324/rlvr/blob/main/aime-2024-verl.parquet) |
| AIME 2025 | 训练期验证与离线评测；30 题，与 2024 年合并为 AIME60 | [评测 parquet](https://huggingface.co/datasets/Ottoman6324/rlvr/blob/main/aime-2025-verl.parquet) |

下载评测文件后，在示例 YAML 中填写本地路径。面板构建程序核对文件 SHA-256 和两个端点的 prompt token IDs。E1 与 E3 自由生成共用 188 道题，每题 4 个请求种子，每个条件共 752 条。种子由题号与采样序号确定。每次请求生成一条回答，temperature=1、top_p=1、top_k=−1、repetition_penalty=1，允许 EOS 提前结束，上限 8192 个生成 token。[协议版本与哈希](analysis/protocol.lock.json) · [面板构建](analysis/panel.py) · [采样参数与种子](analysis/protocol.py)

逐回答用冻结的 math_dapo verifier 对照参考答案判分。Pass@1 先取每题四次独立采样的正确率，再按题平均。截断率统计达到 8192 token 的回答；平均长度以生成 token 计；提取失败率统计预测答案为空或无效的回答；EOS 比例统计末 token 为 EOS 的回答；异常特殊 token 比例统计含至少一个非 EOS 特殊 token 的回答。MATH128 与 AIME60 分开统计，在每个面板内按题有放回抽样 10,000 次（种子 42），保留同题所有条件与种子的配对，取 2.5% 和 97.5% 分位数。[生成记录](analysis/worker.py) · [答案判分](analysis/math_dapo.py) · [指标、析因对比与置信区间](phase2/summarize.py)

固定前缀分析另从 MATH128 抽取 8 题，由 S150 每题生成 8 条轨迹。E3 的 token 级分析与 E4 的反向传播共用这 64 条轨迹。E2 直接读取 checkpoint 张量。[固定前缀构建](phase2/pilot_panel.py)

## 执行

以下 Python 命令在具备相应资源的计算节点上运行。在 HPC4 使用 yhbatch 或 yhrun 申请资源。先运行位移统计，再用 CPU 计算健康阶段的相邻区间与共同 Base 参照；后者会与前者的 P→G、G→D 结果交叉核对。

```bash
python analysis/displacement.py  # 1 GPU
python analysis/health.py        # CPU
python analysis/panel.py         # CPU
```

如果原生 verl/FSDP checkpoint 仍保有 rank-local Adam 分片，可运行 `python analysis/optimizer_counts.py` 检查实际更新次数。它读取 ZIP 中的元数据和 step 标量。

先在一张 GPU 上检查独立头的移植、重载和短生成。

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python analysis/worker.py E0B0W1 --smoke
```

之后在两个独立的单卡 allocation 中分别运行 `bash scripts/conditions.sh 0` 和 `bash scripts/conditions.sh 1`。两组任务覆盖全部八个 E/B/W 条件和 Early/Middle/Late 双向移植。每个 worker 临时构建一个模型，保存逐参数来源，检查 vLLM 实例的 E/W 存储与权重哈希。两个完整端点还会比较解除绑定前后的 Transformers logits。细粒度干预可单独运行，例如 `python analysis/worker.py D-q_proj`，表示在 D 上移植 G 的 Q projection。

运行 `python analysis/results.py` 汇总完整配对面板，生成 Markdown、CSV、图表和 bootstrap JSON。若要统计 Slurm GPU-hours，在输出目录创建 gpu_jobs.txt，每行一个本实验的 GPU 作业号，先运行 `python analysis/accounting.py`。

## 输出与解释

| 文件 | 内容 |
|---|---|
| parameter_displacement.csv、layer_displacement.csv | 参数数量、绝对净位移能量、能量占比、RMS、相对位移和集中倍数 |
| healthy_checkpoint_displacement.csv、healthy_vs_target.csv | 共同 Base 与相邻区间的位移，以及健康区间与目标区间的倍数对照 |
| panel.json、sources/、generations/ | 固定题目与种子、条件参数来源、完整 token 和打分 |
| endpoint_effects.csv、condition_metrics.csv | D−G、长度、截断、答案提取与特殊结束符 |
| factorial_results.csv、factorial_effects.csv、factorial_bootstrap.json | 八组准确率、主效应、交互项和 LM Head 条件效应 |
| transplant_results.csv、displacement_vs_damage.csv | 双向移植的损伤、恢复以及参数能量 |
| finding1_replication_report.md | 假设判断、已完成面板及缺失项 |

共享 E/H 在总能量中计一次。层区间与投影分组有重叠，各自解读。bootstrap 在每个面板内按题有放回抽样 10000 次，保留该题的所有种子与条件，报告百分位 95% CI。退化头的平均正效应与 B×W 的正向差中差分别检验平均收益和 Backbone 特定补偿。

打分器沿用 verl 的 math_dapo.py，保留上游版权声明与 [Apache 2.0 许可证](third_party/verl-LICENSE)。

## Phase II · E/H 与 Backbone

Phase II 复用同一配置、面板、打分器和请求种子。示例对应 B256 的 S150、S200、S250、S300；补齐配置中的 `phase2.later`，先执行 `python analysis/panel.py`。本实验中 B64、B128 未训练。以下命令从仓库根目录执行；GPU 阶段放在调度器分配内，每个进程使用一张卡。结果写入配置的 `output/phase2/`。

| 分析 | 入口和产物 |
|---|---|
| E1 自然绑权移植及角色拆分 | `python -m phase2.conditions` 列出 16 组参数；逐行传给 `python -m phase2.evaluate`，将逐题原始生成写入 generations/，BF16 张量来源和哈希写入 sources/。参数顺序是起点、绑权模式、输入 Embedding、输出 Head、Backbone；Final RMSNorm 随 Backbone。|
| E2 净位移与时间一致性 | `python -m phase2.dynamics` 流式读取同轨迹 checkpoint，以 FP32 差分、FP64 累积得到 b256_direct.csv。随后运行 `python -m phase2.plot_dynamics`。图的横轴为 checkpoint step，跨窗口比较需结合实际 Adam 更新计数。|
| 固定面板 | `python -m phase2.pilot_panel` 从 MATH128 固定抽取 8 题，由 S150 每题采样 8 次，写出 pilot/fixed.json，含原始 token、mask、reward、advantage。|
| E3 插值与 logits 分解 | 固定面板就绪后运行 `python -m phase2.geometry`。输出 3×3 网格、中心半宽 0.25 的额外四点、完整词表 KL 与 logits 分解的 Gram 矩阵。另用 `python -m phase2.grid_generate` 评测三个非角点的自由生成。|
| E4 梯度传播与聚合 | 在同一面板分别运行 `python -m phase2.gradients natural STEP`（150、200、250、300）及 `python -m phase2.gradients crossed STEP`（150、300）。每个条件保存原始测量。局部目标使用共同 token 分母，梯度路径分解包含原生 tied autograd 对照。|
| 汇总 | E1 和网格自由生成完成后运行 `python -m phase2.summarize`，输出六项生成指标、题级配对区间与交互图。geometry 和全部 gradients 任务完成后运行 `python -m phase2.mechanism_results`，输出二维曲面、有限差分曲率、logits 方向关系和逐层传播曲线。|

例如，`python -m phase2.evaluate 150 tied 1 1 0` 在 S150 Backbone 上移入 S300 的共享 E/H。将模式改为 `split` 会分别构造输入与输出权重。同一条件可根据已落盘的题号和种子继续生成。每个输出目录对应一套固定的 checkpoint、面板与协议。resources/ 记录阶段耗时及当前进程 PyTorch CUDA 分配器峰值；GPU-hours 使用实际调度分配时长计算。

运行 `python -m phase2.report` 从已完成的分析表生成 `finding1_phase2_report.md`。效应表中的概率差以 0–1 为单位。

### 分析实现索引

| 任务 | 实现 |
|---|---|
| E1 双向移植与角色拆分 | [条件枚举](phase2/conditions.py) · [逐张量来源与模型构建](phase2/evaluate.py) · [运行时权重核验](analysis/worker.py) · [主效应、交互与配对区间](phase2/summarize.py) |
| E2 参数净位移与时间一致性 | [位移与夹角计算](phase2/dynamics.py) · [作图](phase2/plot_dynamics.py) · [Adam 更新计数](analysis/optimizer_counts.py) |
| E3 插值与功能几何 | [固定前缀的 NLL、KL、熵与 logits 分解](phase2/geometry.py) · [三个插值点的自由生成与断点续跑](phase2/grid_generate.py) |
| E4 梯度传播与聚合 | [自然梯度、共享权重路径分解、交叉 VJP](phase2/gradients.py) · [几何与梯度结果汇总、绘图](phase2/mechanism_results.py) |
| 资源与报告 | [阶段耗时与显存峰值](phase2/resources.py) · [Slurm 资源统计](analysis/accounting.py) · [Phase II 报告](phase2/report.py) |

## A100 持续退化续训滤波

[算法、验证结果与 HPC4 运行入口](a100/README.md) 使用独立的 verl 副本，在原生 AdamW 提出完整增量后处理共享 E/H。

[原始设计文档](docs/A100_RLVR_Filter_Design/README.md) · [算法与实验方案](docs/A100_RLVR_Filter_Design/A100_Algorithm_and_Experiment_Plan_ZH.md) · [实现要求](docs/A100_RLVR_Filter_Design/CODEX_A100_IMPLEMENT_ZH.md) · [完整设计包](docs/A100_RLVR_Filter_Design_20261217.zip)
