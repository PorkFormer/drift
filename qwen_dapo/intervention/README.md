# Qwen3-1.7B-Base DAPO · S300 干预续训

输入为 dapo8k_s300_qwen3_1p7b_base_fast8m/checkpoints/global_step_300，恢复原始 8 个 rank 的模型、Adam、学习率调度器、随机状态和数据加载器。对照为 dapo8k_s400_qwen3_1p7b_base_resume300 的 S301–S320。实验目录在本机 /data/h100/runs/dapo8k_s320_qwen3_1p7b_base_mask267_from300，容器中 /runs 指向同一目录。可在本机对一个全新输出目录运行 bash deploy.sh，并指定带有相同前缀的新名字。脚本依赖原有 h100-ncbr 容器、数据和代码挂载。

## 训练差异

* 从对照的 resolved_config.yaml 派生，训练终点从 400 改为 320，学习率仍是常数 1e-6，S310 和 S320 验证，S320 存档。原始 S300 及历史续训目录都不作为写入目标。训练脚本仅写本地日志。实验后续由独立服务同步数值指标，部署脚本不会启动该服务。
* 当前 verl 的 vLLM 训练服务已调用 monkey_patch_compute_logits，在采样前把从 len(tokenizer) 开始的 logits 设为负无穷。训练分支加上词表边界、首批执行证据和逐回答越界检查。无法从没有保存原始 ID 的旧任务回溯验证其每一次 rollout。历史无屏蔽离线评测不能替代训练期 token 记录。
* 此次在副本中的 FSDP prepare_model_outputs 路径加入相同支持集约束。先缩放温度，再将末 267 个 logit 写为 −10000，覆盖 old log probability、熵和 PPO actor update。有限负值规避熵公式中的 0 乘负无穷，概率在本精度下为零。验证脚本用有效词表切片对照 Flash Attention 交叉熵和反向梯度。没有冻结参数或清除 Adam 动量，即使对应输出梯度为零，权重仍可变化。
* actor/entropy 和 actor/grad_norm 的定义会受到归一化范围的直接影响。不能仅凭这两项变小判断生成恢复。优先看训练截断率、平均长度、答案质量及 S320 用同样解码协议的离线结果。比较的是两条训练轨迹，动态筛选会改变保留样本，没有多次训练重复。

## 日志与自动分析

driver.log 和 train.log 记录启动和训练。policy_audit.jsonl 包含实际恢复、采样器、首次响应、旧策略与更新各 rank 的使用证据。responses.jsonl 逐候选批和保留批统计，retained 是候选子集，不能再加总。metrics.jsonl 是训练每步结果。progress.py 加实验目录路径可查看与原分支相同步数的比较。exit.txt 在启动脚本退出时记录阶段和退出码。

训练后 verify.py 核对步数、保留组数、非有限值、策略路径和权重文件，随后自动对 S320 在 24 道训练题上分别开启和关闭采样屏蔽，每题贪心一次、温度 1 三次，最大 8192 token。与 S300、历史 S320 的同种子结果比较。参考答案、panel.json 和判分函数沿用前两轮实验。baselines.json 是原始生成文件经 compare.evaluate 生成的逐条分数。evaluation/summary.csv 和 contrasts.csv 分别统计全部条件和按题配对的百分位 95% 区间，training_comparison.csv 汇总训练指标。离线评测不能代表未见题集。

## 从干预 S320 续训至 S400

本目录是针对本机 Qwen3-1.7B-Base 和指定 verl 版本的实验脚本。容器需要挂载 `/models/Qwen3-1.7B-Base`、`/workspace/h100/verl`、`/workspace/h100/experiments/qwen3_4b_reproduction` 和 `/runs`。第一段还依赖原 S300 分片、原续训的 resolved_config.yaml 和 local_assets.json。setup.py 只修改运行目录下的 verl 副本，源代码匹配失败时会退出。保留 Python 断言，不要用优化模式运行。

在仓库根目录按顺序运行两段。第一段使用默认目录名，确认其 exit.txt 为 `phase=complete exit=0` 后再运行第二段。两条命令都会启动后台训练，输出目录已存在时拒绝启动。

1. `bash qwen_dapo/intervention/deploy.sh` 从原始 S300 恢复并训练到 S320。
2. `bash qwen_dapo/intervention/continue400/deploy.sh` 从已验证的干预 S320 恢复，沿用第一段的代码副本与配置，输出到 `/runs/dapo8k_s400_qwen3_1p7b_base_mask267_from320`。启动检查包括 8 张卡的空闲显存和四个检查点所需空间。每 10 步验证，每 20 步保存。
3. 在宿主机执行 `python3 qwen_dapo/intervention/continue400/progress.py /data/h100/runs/dapo8k_s400_qwen3_1p7b_base_mask267_from320` 查看同期对照。monitor.jsonl 每两分钟记录 GPU、磁盘和告警。以 exit.txt 和 verified_checkpoints.json 确认训练、校验与评测完成。

## 离线评测输入与输出

panel.json 和 refs.json 固定 24 道 DAPO 训练题的提示、输入 ID 和参考答案。两份 baselines.json 是比较脚本所需的逐回答对照分数，第一段使用原 S300 与原 S320，第二段使用干预 S320 与原 S400。每个条件均含 24 条贪心与 72 条采样。改变面板、解码设置或计分逻辑时需重算对照分数。

评测写完后，在宿主机运行 `python3 qwen_dapo/intervention/continue400/im_end.py`。脚本读取本机 tokenizer 和两个干预目录下已有的 evaluation/{raw,masked}.jsonl。若存在 qwen_dapo/token_audit 下原分支的 S*.jsonl 和 masked/S*.jsonl，也一并纳入。每个文件必须完整包含 96 条回答。结果写入脚本旁的 im_end_summary.csv 和 im_end_responses.csv。post 计入回答中首次 151645 之后的全部 ID，不含该标记自身。overlap 是续写中未映射 ID 的数量，union 按位置去重。训练日志中的 special_rate 无法替代该统计。
