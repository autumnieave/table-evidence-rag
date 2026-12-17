# 04 · 从自然语言到可复算的财务结果

[Agent 编排](03-agent.md) · [模块索引](../README.md) · [下一步：流式服务与引用](05-serving.md)

财务工具要分别回答两个问题：SQL 能不能执行，返回值能不能用于用户要求的计算。即使前一个检查通过了，也要继续核对口径。

## 取数与计算

| 步骤 | 关键实现 | 检查项 |
| --- | --- | --- |
| 解析问题 | [financial_context.py](../../src/tools/financial_context.py) | 公司、指标、年度或季度、比较要求 |
| 生成并校验 SQL | [native_financial.py](../../src/tools/native_financial.py) · [sql_validator.py](../../src/tools/sql_validator.py) | 只读查询、允许的表与字段、结果行数、编译校验 |
| 核对来源 | [financial_sources.py](../../src/tools/financial_sources.py) | 需要认证的净利润是否有匹配来源，能否标注为合并口径 |
| 转换与比较 | [financial_facts.py](../../src/tools/financial_facts.py) | 保留执行原值与单位，用 `Decimal` 换算，按指定方向计算差额 |

原生财务工具先通过 `enforce_select_limit` 限制结果行数，再用 `validate_sql` 核对表和字段，并在执行前用 `compile_check` 做编译检查。独立的 [SQL 守卫](../../src/tools/sql_guard.py)保留用于兼容性回归，当前查数流程不经过它。

## 为什么要保留 SQL 原行

假设一张年报表用万元存储金额，用户要求比较本年与上年并以元表示。程序需要两条公司和报告期都能确认的记录，而非一段模型生成的摘要。

```text
本年金额（元） = 本年原值（万元）× 10,000
变化额（元）   = 本年金额（元）− 上年金额（元）
```

支持的年度比较由 `prepare_annual_comparison`、`annual_comparison_sql` 和 `render_annual_comparison` 衔接。缺基期或身份冲突时保留可确认部分并说明缺项，不能默认上年为零。实际案例见[两轮补充条件与差额复验](../评估报告/最终同版本Agent双组比较_20261208.md#澄清后能否保留比较要求)。

另一种错误是把合并净利润当作归母净利润。即便两个字段在某一年数值相近，也不能据此互换。[数据修正与回归](../评估报告/财务抽取入口修复与离线验收_20261207.md#已知源数据错误与生成遗漏)记录了如何区分源数据错误与生成遗漏。

## 纯查数和混合问答

在 [40 题留出对照](../experiments/Agent双组留出人评结果与P0收口_20261216.md)中，两套方案对固定快照的纯 SQL 查数都完成了 **6/6**。需要同时使用研报和 SQL 时，单 Agent 完成 **4/6**，串行多 Agent 完成 **1/6**。这里按整题计分，不能据此推算任意 SQL 的生成准确率。

排查混合题时，先对照用户指定的来源和实际工具调用，再检查执行原行与计算过程。例如[毛利率案例](../case-study.md)中，公司整体数据可复算，但不能回答业务分部问题。

[数据库定义](../../database/schema.sql) · [SQL 校验测试](../../tests/finance/test_sql_validator.py) · [财务原值测试](../../tests/finance/test_financial_facts.py) · [来源认证测试](../../tests/finance/test_financial_sources.py)
