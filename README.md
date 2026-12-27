# ShopAgent-RL

在 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 中复现 **Qwen3.5-2B** 购物智能体的后训练流程。智能体需要从用户描述中提取预算和规格，搜索商品、查看候选、选择型号，最后调用购买工具。环境根据实际购买结果判定任务是否完成。

**在同一组 200 道购物任务上，严格成功率从 Baseline 的 0.5% 提升到 SFT 的 62.0%，GRPO step 500 达到 64.5%。** 最大的改善出现在监督微调阶段。继续做在线强化学习后，错误购买减少了，但部分任务出现了更多重复操作。

[逐题配对分析](outputs/evaluation/m6-4-paired-analysis.json) · [成功与失败案例](outputs/evaluation/m6-4-case-review.md) · [双 Judge 对比](outputs/evaluation/m7-dual-judge-codemax/model_comparison.json) · [训练曲线](#训练曲线) · [离线复核](#离线复核)

## Final-200 Clean 复现结果

下表来自本仓库保存的评测轨迹。点击模型名称可查看该次运行的汇总、逐题轨迹和 HTML 报告。

| 模型 | 严格成功 | 成功率 | 平均 Reward | 平均执行步数 | 错误购买 | 重复循环 | 运行错误 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Qwen3.5-2B](outputs/evaluation/baseline/) | 1/200 | 0.5% | −0.1478 | 6.310 | 0 | 47 | 4 |
| [SFT Stage C](outputs/evaluation/m6-2-sft-stage-c/) | 124/200 | 62.0% | 0.4815 | 8.025 | 27 | 2 | 0 |
| [GRPO step 300](outputs/evaluation/m6-2-grpo-step300/) | 121/200 | 60.5% | 0.4648 | 8.075 | 29 | 0 | 0 |
| [GRPO step 500](outputs/evaluation/m6-2-grpo-step500/) | **129/200** | **64.5%** | **0.5473** | 8.625 | 13 | 7 | 2 |

每题运行一次，温度为 0，最多执行 35 个环境步。严格成功要求轨迹完整结束，终局为 `gold_purchase` 且 `reward_valid=true`。错误购买只统计 `wrong_purchase`，购买部分符合要求的替代品单独计分。运行错误保留在分母中。详见[任务清单](data/evaluation/tasks.jsonl)、[冻结配置](outputs/evaluation/final200-clean-freeze-m6-1.json)和[分母核验](outputs/evaluation/m6-3-denominator-check.json)。

### 哪些任务发生了变化？

- **Baseline → SFT**　Baseline 有 138 题因无效动作达到上限而结束，SFT 将这一数字降到 4 题。以任务 11282 为例，用户要求粉色童鞋、26 码、内长 17.5 cm，预算约 70 元。Baseline 连续 4 次被动作检查拦截，SFT 选对了颜色和尺码，以 69 元完成购买。
- **SFT → GRPO step 500**　按任务 ID 配对后，13 题从失败变为成功，8 题从成功变为失败，净增 5 题，即 2.5 个百分点。错误购买从 27 题降至 13 题，平均执行步数增加 0.6 步，重复循环从 2 题增至 7 题。
- **检查点差异**　[续训至 step 400 的记录](outputs/models/grpo-resume-110-to-400/run_summary.json)显示，该次续训中 step 300 的验证集平均奖励最高。它在[正式任务上的成功率](outputs/evaluation/m6-4-step300-paired-analysis.json)低于 SFT。step 500 是另一份评测记录。单次 200 题对比不足以证明 GRPO 在不同训练轮次中都能稳定提升。

## 训练方法

**Baseline → SFT → GRPO → Evaluation**

1. **Baseline**　通过 vLLM 提供 Qwen/Qwen3.5-2B 的工具调用接口，记录每次动作、环境返回和终局。运行契约为 ShopSimulator Environment v2.1、Reward v3、Observation v2 和 Tool Schema v2。
2. **SFT**　使用 LoRA 分三阶段训练。只监督助手动作和工具调用，用户请求与工具返回作为上下文。每阶段合并后的模型用于下一阶段初始化。下表按实际训练摘要中的样本数统计。
3. **GRPO**　以 Stage C 为起点，通过 veRL 在线采样，每题生成 4 条轨迹。按同题奖励差异筛选可学习的组，记录采样、过滤和优化器更新。可查看[训练配置](configs/grpo.yaml)和[训练诊断](outputs/models/grpo-m5-5-retry2/training_diagnostics.jsonl)。
4. **Evaluation**　对固定任务逐题比较终局、奖励和行为，再用共享评分标准分析轨迹。训练与验证数据必须和正式评测任务隔离。

| SFT 阶段 | 训练样本 | 验证样本 | 训练损失 |
|---|---:|---:|---:|
| [A](outputs/models/sft-curriculum/stage-a/adapter/train_summary.json) | 256 | 28 | 0.4225 |
| [B](outputs/models/sft-curriculum/stage-b/adapter/train_summary.json) | 799 | 88 | 0.3597 |
| [C](outputs/models/sft-curriculum/stage-c/adapter/train_summary.json) | 1,069 | 118 | 0.3316 |

## 训练环境与资源消耗

本次训练使用 **NVIDIA A800-80GB-NVLink（80 GB）**。服务器项目环境中记录的版本为 Python 3.12.3、PyTorch 2.11.0（CUDA 13.0 构建）、veRL 0.8.0、vLLM 0.25.1、Transformers 5.15.0.dev0 和 PEFT 0.20.0。这些版本来自训练后检查的环境。

| 阶段 | 耗时 | 计时范围 |
|---|---:|---|
| SFT A | 20 分 08 秒 | 训练摘要中的 `train_runtime` |
| SFT B | 1 小时 10 分 40 秒 | 同上 |
| SFT C | 1 小时 34 分 51 秒 | 同上 |
| GRPO 续训 | 14 小时 24 分 31 秒 | 从完整的 `global_step_110` 恢复到 step 500 的进度条计时 |

三个 SFT 阶段合计约 **3 小时 06 分**，不含阶段间权重合并。GRPO 续训耗时不含前 110 步和此前失败重试。后续 390 步均记录了优化器更新，单步耗时中位数为 **91.09 秒**。Actor 记录的峰值已分配显存为 **52.23 GiB**，峰值预留显存为 **69.54 GiB**。预留量包含已分配部分，两项不能相加，也不能据此推算整卡峰值。

### 从显存不足到完成 500 步

早期尝试遇到显存不足和训练中断。最终运行降低了 rollout 显存预算与并发，调整了 Actor 计算和动态采样策略，并提高检查点保存频率。下表列出[恢复脚本](outputs/grpo-m5-5-retry2/recover_grpo.sh)中实际使用的 Hydra 覆盖项。直接使用[默认配置](configs/grpo.yaml)会得到不同设置。

| 参数 | 续训值 | 作用 |
|---|---:|---|
| `actor_rollout_ref.rollout.gpu_memory_utilization` | `0.30` | 限制 rollout 引擎的显存预算，给训练留出空间 |
| `actor_rollout_ref.rollout.max_num_seqs` | `4` | 限制同时处理的序列数，控制 KV 缓存压力 |
| `actor_rollout_ref.actor.calculate_entropy` | `false` | 关闭 Actor 的熵计算 |
| `actor_rollout_ref.model.enable_activation_offload` | `false` | 关闭激活值卸载，避免对应的主机与显卡间传输 |
| `shopping_dynamic_sampling.max_consecutive_skipped_updates` | `50` | 动态采样连续跳过更新的上限，单位为次 |
| `trainer.save_freq` | `10` | 每 10 步保存一次检查点，缩小中断后的回退范围 |

恢复时需要完整的 `global_step_110` 目录，包括 Actor 权重、优化器状态、额外训练状态和数据加载器状态。仅有 LoRA 适配器无法原位续训。本次组合设置下成功完成训练，各项设置的独立贡献尚未通过消融实验验证。

### 训练曲线

![GRPO 训练与验证奖励、Actor 显存峰值、单步耗时及 SFT 三阶段损失](assets/training/training.svg)

[下载逐步指标 CSV](assets/training/grpo-110-500.csv) · [查看原尺寸图表](assets/training/training.svg)

- **训练奖励**取自 `critic/rewards/mean`，灰线为每步原值，蓝线为最近 20 步均值。下方三张 SFT 损失图使用各阶段独立的步数。
- **验证奖励**取自 `val-core/shopsimulator/reward/mean@1`。step 110 为恢复起点，后续每 50 步验证一次。CSV 中空白代表该步无对应观测。
- **检查点选择**需要区分两条训练记录。本图的续训运行到 step 500，验证奖励在 step 400 达到最高值 0.4186，step 500 为 0.3543。上方 Final-200 表格使用这条训练的最终检查点。表格中的 step 300 来自[另一条续训至 400 步的运行](outputs/models/grpo-resume-110-to-400/run_summary.json)，其验证奖励峰值为 0.4277。两者不能当成同一条训练曲线上的相邻评测结果。

## 双 Judge 轨迹分析

DeepSeek-V4-Flash 为每题整理一份共享评分标准，DeepSeek-V4-Pro 根据轨迹证据判断需求满足情况，并评价搜索策略、候选利用、证据核验等行为。严格成功率始终由环境终局计算。

| 模型 | 有效判分 | 无效 | 未判分 | 有效覆盖率 | 证据核验均分（满分 2） |
|---|---:|---:|---:|---:|---:|
| [Baseline](outputs/evaluation/m7-dual-judge-codemax/baseline/evaluation_summary.json) | 193 | 3 | 4 | 96.5% | 0.59 |
| [SFT](outputs/evaluation/m7-dual-judge-codemax/sft/evaluation_summary.json) | 169 | 31 | 0 | 84.5% | 1.09 |
| [GRPO step 500](outputs/evaluation/m7-dual-judge-codemax/grpo/evaluation_summary.json) | 168 | 30 | 2 | 84.0% | 1.37 |

覆盖率按 200 题计算，维度均分只使用有效判分。三组有效样本不同，比较均分时需考虑缺失偏差。Baseline 复用了 149 条 SiliconFlow 记录，其余新请求由 Codemax 处理。详见[评分配置](outputs/evaluation/m7-dual-judge-codemax/manifest.json)和[逐题评分标准](outputs/evaluation/m7-dual-judge-codemax/shared/rubrics.jsonl)。

## 离线复核

用 Python 3.10+ 在仓库根目录执行以下命令。它只读取已保存的轨迹，无需 GPU、模型权重或 Judge API。

```bash
git clone https://github.com/saveTheAshore/ShopAgent-RL.git
cd ShopAgent-RL
for run in baseline m6-2-sft-stage-c m6-2-grpo-step300 m6-2-grpo-step500; do
  echo "$run"
  PYTHONPATH=src python3 -m shopping_grpo.cli evaluate \
    "outputs/evaluation/$run/trajectories.jsonl"
done
```

核对输出中的 `trajectory_count` 和 `strict_gold_success_count`。四组轨迹应各有 200 条，严格成功数依次为 1、124、121、129。下载各目录中的 `report.html` 后，可用浏览器查看具体案例。

## 在线复现入口

完整训练需要 Linux、兼容 CUDA 的 GPU、uv 和模型访问权限。建议在独立工作目录运行，避免覆盖已归档的结果。

| 环节 | 入口与用途 |
|---|---|
| 安装 | `bash scripts/setup.sh` 创建主环境和模拟器环境，默认分别使用 Python 3.12 和 3.10 |
| 启动服务 | 分别在两个终端运行 `bash scripts/start_environment.sh` 和 `bash scripts/serve_model.sh Qwen/Qwen3.5-2B` |
| Baseline | 服务就绪后用 `bash scripts/evaluate.sh my-baseline` 执行正式评测 |
| SFT | 用 `bash scripts/sft_curriculum.sh --dry-run` 检查阶段配置，确认后去掉 `--dry-run` 训练 |
| GRPO | 准备好 Stage C 合并权重后，用 `bash scripts/grpo.sh --model outputs/models/sft-curriculum/stage-c/merged --dry-run` 检查默认启动参数。复用上述设置时，在命令末尾加 `--` 并按 `参数=值` 传入六项覆盖值 |
| 评测 | 依次加载待测模型，运行 `bash scripts/evaluate.sh NAME`，每次使用新的目录名。step 500 需确认 LoRA 适配器已加载 |

仓库提供训练摘要、诊断、模型配置和评测记录，**不含完整模型权重或可直接恢复训练的全套检查点**。部分归档文件已将服务器绝对路径改为相对路径，[复跑审计](outputs/evaluation/m6-5-rerun-audit.json)中的原始校验值对应路径替换前的文件。

## 项目来源

基础代码来自 [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon/tree/13d2b63)，模拟器来源见[内嵌版本记录](environments/ShopSimulator/EMBEDDED_SOURCE.json)。本仓库保留了复现中对模拟器、依赖安装和 GRPO 参数传递的修改，并提供[双 Judge 评测脚本](scripts/run_dual_judge_eval.py)及本次复现的训练和评测产物。
