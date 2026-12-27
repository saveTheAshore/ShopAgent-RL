# M6-4 按题配对结果与案例抽查

来源为 Base、SFT Stage C 和已加载 GRPO step 500 LoRA adapter 的三组 M6-2 轨迹。三组均配对同一组 200 个 task_id。

## 汇总

| 模型 | 严格成功 | 平均 Reward | 平均步数 | repeat_loop | 重复相同动作 | Guard 拒绝 | 基础设施错误 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 1/200 | -0.147750 | 6.3100 | 47 | 333 | 781 | 4 |
| SFT Stage C | 124/200 | 0.481477 | 8.0250 | 2 | 192 | 20 | 0 |
| GRPO step 500 | 129/200 | 0.547348 | 8.6250 | 7 | 279 | 49 | 2 |

基础设施错误均为 `ContextBudgetError`。重复相同动作统计的是同一轨迹内重复出现的 tool_name 与参数组合。Guard 拒绝按 blocked_tool_calls 逐次计数。

| 配对变化 | 失败转成功 | 成功转失败 | 平均 Reward 差 | 平均步数差 | Guard 拒绝总差 |
|---|---:|---:|---:|---:|---:|
| Base → SFT | 123 | 0 | +0.629227 | +1.7150 | -761 |
| SFT → GRPO | 13 | 8 | +0.065871 | +0.6000 | +29 |
| Base → GRPO | 128 | 0 | +0.695098 | +2.3150 | -732 |

SFT 将 repeat_loop 从 47 题降至 2 题，GRPO 增至 7 题。GRPO 相对 SFT 减少了 14 次严格成功之外的错误购买，但多出 5 道 repeat_loop 终局和 2 道基础设施错误。

## 案例抽查

### task_id 17354

用户要黄皮秋冬保湿粉底液和 W02 自然肤色。Base 在 back_to_search 后重复相同搜索词，最终 repeat_loop，Reward 为 -0.65。SFT 与 GRPO 都打开 ASIN `762778009049`，选择 W02 并完成购买，均为 gold_purchase，Reward 为 1.0。

### task_id 11282

用户要冰雪奇缘女童粉色 26 码、内长 17.5 cm、预算约 70 元。Base 有 4 次 Guard 拒绝后以 invalid_action_limit 结束。SFT 与 GRPO 都选择 26 码内长 17.5 cm 和 779 粉红色，购买价 69 元，均为 gold_purchase。

### task_id 21031

用户要求珠宝拍摄灯包含微距镜头和散射滤镜。Base 有 3 次 Guard 拒绝后停止。SFT 购买 248 元的三色聚光灯变体，终局为 partial_alternative_purchase。GRPO 又选择带微距的 339 元变体，终局为 gold_purchase。

### task_id 15638

用户要浅绿色短袖美容师工作服。SFT 买了米白色套装，价格 488 元，终局为 wrong_purchase。GRPO 在第一款候选后重新搜索浅绿色，买到浅绿色套装，价格 268 元，终局为 gold_purchase。Base 有 3 次 Guard 拒绝后以 invalid_action_limit 结束。

### task_id 5833

SFT 购买亿力布艺清洁机插电款，价格 399 元，终局为 gold_purchase。GRPO 在同一 ASIN 上改选附送清洁液的 409 元变体，超过用户 400 元预算，终局为 wrong_purchase。Base 在重复搜索后触发 repeat_loop。

### task_id 8497

SFT 选择“平安扣”规格并完成 gold_purchase。GRPO 购买同一 ASIN，但把规格改为“甜甜圈”，终局降为 partial_alternative_purchase。

配对数字和完整 task_id 列表见 `m6-4-paired-analysis.json`。
