# Shopping GRPO 学习与复现计划

## 项目理解

项目目标是让 Qwen3.5-2B 在 ShopSimulator 中根据中文购物需求完成搜索、候选核验、规格选择和购买决策，并用统一的留出任务比较 **Baseline → SFT → GRPO → Evaluation**。SFT 从教师成功轨迹学习工具策略，GRPO 用当前模型在线采样的终局奖励改进策略。[项目概览](README.md)

技术栈包括 `uv`、Linux/NVIDIA CUDA、PyTorch、Transformers、PEFT LoRA、veRL 0.8.0、Ray 和 vLLM。训练环境使用 Python 3.12，ShopSimulator 使用独立的 Python 3.10 环境。运行契约为 **ShopSimulator Environment v2.1、Reward v3、observation v2、tool schema v2**。严格成功要求完整的 `gold_purchase` 终局且 `reward_valid=true`。[依赖](pyproject.toml) · [仓库契约](AGENTS.md)

| 目录 | 职责 |
|---|---|
| `environments/ShopSimulator/` | 冻结的商品数据、搜索环境、状态转换与终局奖励 |
| `src/shopping_grpo/environment/` | 环境客户端、动作校验、Observation 投影与上下文预算 |
| `src/shopping_grpo/collection/` | 教师轨迹验收与 SFT 数据构造 |
| `src/shopping_grpo/training/` | SFT 标签构造、GRPO AgentLoop 与动态采样 |
| `src/shopping_grpo/evaluation/` | 轨迹采集、确定性指标、Rubric 与 Judge 组件 |
| `scripts/`、`configs/` | 安装、训练、服务、评估入口和运行配置 |
| `data/`、`examples/`、`tests/` | 数据及清单、离线轨迹样例、契约与回归测试 |
| `docs/`、`experiments/` | 设计协议、已报告实验的配置与摘要 |

主计划选用 Pure V4 A → B → C SFT 配方和仓库现成数据。README 的 `scripts/sft.sh` 使用另一套 800/200 划分。历史结果使用不同的数据哈希，本次验收以当前锁定的配置和 Final-200 Clean 实测为准。训练、模型合并或导出合并权重、正式 200 题评估都在用户明确要求执行相应步骤后开始。[SFT 配方](docs/sft.md) · [历史比较](experiments/comparison.md)

## M1 · 用 CPU 读懂一条 Agent 轨迹

- [x] **M1-1** 用 Python 3.12 在仓库根目录运行 `PYTHONPATH=src python -m shopping_grpo.cli smoke`，确认五项契约检查通过。
- [x] **M1-2** 运行 `PYTHONPATH=src python -m shopping_grpo.cli evaluate examples/trajectories.jsonl`，识别 `gold_purchase`、`wrong_purchase` 和 `max_steps` 三种终局。
- [x] **M1-3** 追踪一次 `reset → tool call → step → observation → terminal → release`，标出每一步的输入、输出和状态变化。
- [x] **M1-4** 用 `configs/tools.json` 和 `src/shopping_grpo/environment/actions.py` 解释一个格式正确但当前页面不允许的调用。
- [x] **M1-5** 对一条购买轨迹逐项核对品类、最终变体价格、Reward 和 `reward_valid`，说明它是否计入严格成功。[Reward v3](docs/reward-v3.md)

**验收**　能从轨迹中定位首个动作错误，并解释终局得分。

## M2 · 装好运行环境并冻结数据

- [x] **M2-1** 在 Linux/NVIDIA 服务器检查驱动、GPU 显存和磁盘。GRPO 参考配置在单卡 96 GB 上验证。
- [x] **M2-2** 运行 `bash scripts/setup.sh`，检查依赖安装、商品数据校验、索引构建和 veRL 补丁结果。
- [x] **M2-3** 运行 `bash scripts/start_environment.sh`，用 `.venv/bin/python scripts/smoke_shop_env.py` 验证一次环境交互。
- [x] **M2-4** 核对 SFT 源数据、课程清单、GRPO Parquet 和 Final-200 Clean 的版本或哈希。
- [x] **M2-5** 从实际 SFT 和 GRPO 输入提取 `task_id`，确认与 `data/evaluation/tasks.jsonl` 的交集为空。
- [x] **M2-6** 从 GRPO 验证集固定 10 道共用回归任务，确认它们与梯度数据及正式留出集分离。清单为 `outputs/regression/tasks.jsonl`，以 seed `42` 从排序后的验证 ID 抽取。

**验收**　环境可重置、执行动作和释放会话，数据输入和回归任务可复核。

## M3 · 建立 Baseline

- [x] **M3-1** 用 `bash scripts/serve_model.sh Qwen/Qwen3.5-2B` 启动 Base，确认 vLLM 能解析并返回结构化 tool call。
- [x] **M3-2** 将共用回归任务传给 `scripts/evaluate_shop_benchmark.py --benchmark`，保存 Base 的轨迹和汇总。
- [x] **M3-3** 检查至少一条失败轨迹，区分模型动作问题、上下文问题和环境或服务错误。

**验收**　得到可与后续 checkpoint 按 `task_id` 配对的 Base 回归结果。

## M4 · 复现 Action-only LoRA SFT

- [x] **M4-1** 从 `data/sft_pure_v4/all.jsonl` 抽一条教师样本，配对 `tool_call_id`，定位最终购买动作。
- [x] **M4-2** 用保存了终局的轨迹，对照 `src/shopping_grpo/collection/sft.py` 检查一条成功样本如何通过筛选。
- [x] **M4-3** 用目标 tokenizer 检查一条样本的 labels，确认 assistant 和 tool call 有监督标签，用户和工具返回只作上下文。
- [x] **M4-4** 运行 `bash scripts/sft_curriculum.sh --dry-run`，核对 A/B/C 阶段的 256、799、1,073 条训练样本及上一阶段合并权重的传递路径。[课程清单说明](data/sft_curriculum/README.md)
- [x] **M4-5** 在明确授权后依次执行 A、B、C 阶段，检查各阶段的 adapter、合并权重和验证 loss。
- [x] **M4-6** 用 vLLM 加载 `outputs/models/sft-curriculum/stage-c/merged`，在共用任务上比较合法调用、终局和严格成功。

**验收**　Stage C 模型能发出可执行的工具调用，有可与 Base 配对的回归轨迹，并可作为 GRPO 初始策略。

## M5 · 复现 veRL 在线 GRPO

- [x] **M5-1** 用 `bash scripts/grpo.sh --model outputs/models/sft-curriculum/stage-c/merged --dry-run` 核对模型、Parquet 和 Hydra 参数。
- [x] **M5-2** 在明确授权后用独立输出目录启动短跑，设置训练步数和保存频率，先拿到一个可导出的 checkpoint。
- [x] **M5-3** 从 `training_diagnostics.jsonl` 找到同题四条 rollout、奖励差异、组保留或丢弃原因，以及真正发生的 `optimizer_step`。
- [x] **M5-4** 如果出现无更新，先检查终局效用是否全相同，再检查无效奖励、工具调用或环境错误。
- [x] **M5-5** 在明确授权的训练范围内完成目标运行，用 GRPO 验证集选 checkpoint。
- [x] **M5-6** 在明确授权后用 `scripts/export_grpo.sh` 导出选中的 `global_step_*/actor`，再用 vLLM 加载并跑共用回归任务。[GRPO 配置与导出](docs/grpo.md)

**验收**　诊断日志能证实优化器确实更新，导出模型能完成可复查的在线 rollout。

## M6 · 完成 Final-200 Clean 对比

- [x] **M6-1** 冻结 Base、SFT、GRPO 的模型版本、数据哈希、环境契约和推理协议，包括每题一条 rollout、温度 `0`、最多 35 个环境步。服务器冻结清单为 `outputs/evaluation/final200-clean-freeze-m6-1.json`。
- [x] **M6-2** 在明确授权后分别加载三个模型，使用 `scripts/baseline.sh` 或 `scripts/evaluate.sh NAME` 生成各自的轨迹、汇总和 HTML 报告。服务器产物位于 `outputs/evaluation/baseline`、`outputs/evaluation/m6-2-sft-stage-c` 和 `outputs/evaluation/m6-2-grpo-step500`。
- [x] **M6-3** 核对每个模型的分母都是 200，缺失和报错任务保留在分母中，严格成功与购买成功分别统计。服务器复核记录为 `outputs/evaluation/m6-3-denominator-check.json`。
- [x] **M6-4** 按 `task_id` 比较成功迁移、平均 Reward、步数、循环、Guard 拒绝和基础设施错误，抽查有代表性的涨跌案例。服务器配对分析为 `outputs/evaluation/m6-4-paired-analysis.json`，案例抽查为 `outputs/evaluation/m6-4-case-review.md`。
- [x] **M6-5** 检查保存的模型版本、配置和产物路径是否足以让别人重跑同一协议。服务器复跑审计为 `outputs/evaluation/m6-5-rerun-audit.json`，包含冻结哈希、环境版本、关键源码清单、三组产物校验和启动命令。[Final-200 Clean](docs/evaluation-dataset.md)

**验收**　三组输出覆盖同一份正式任务清单，并能追溯每个配对差异对应的轨迹。

## M7 · 按需复现完整双 Judge 报告

`scripts/evaluate.sh` 覆盖 actor rollout、确定性汇总和 HTML 报告。完整 Flash/Pro 流程需要接入仓库内的 Rubric 与 Judge 组件。[双 Judge 协议](docs/evaluation.md)

- [x] **M7-1** 用代码候选和 Flash 冻结逐题 Rubric，确认三个模型共用同一份评分标准。
- [x] **M7-2** 检查 Pro 输入仅包含允许的轨迹、Rubric 和指标，验证 Gold、Reward 和 raw Observation 的隔离。
- [x] **M7-3** 校验 Judge 输出的 Rubric ID、事件证据及五维分数。
- [x] **M7-4** 用同一分母汇总 Reward、Rubric、轨迹质量和确定性行为四个面板。

**验收**　每个 Judge 结论可回指轨迹证据，评分覆盖率可复核。

验收产物位于 `outputs/evaluation/m7-dual-judge-codemax/`。200 份 Rubric 在模型间共享，三个四面板摘要和配对比较均使用 200 题分母。Baseline 的 149 条历史 Judge 检查点来自硅基流动，其余 51 条 Baseline 及全部 SFT、GRPO 新请求来自 Codemax。有效 Judge 覆盖率分别为 96.5%、84.5% 和 84.0%，invalid 与 not_judged 结果保留在固定分母中。
