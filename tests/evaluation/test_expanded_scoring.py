"""扩展集评分器的合成离线样例，不依赖本地题集或服务。"""

import pytest

from eval.expanded_scoring import score_answer


FIRST = {"table": "利润表", "period": "2024A", "metric": "营业收入", "unit": "百万元", "value": "1234.0"}
SECOND = {**FIRST, "period": "2025E", "value": "1000"}
ACTUAL = "利润表：2024A 营业收入 1,234 百万元（实际）"
FORECAST = "利润表：2025E 营业收入 1000 百万元（预测）"
CHANGE = "后列减前列=-234.00 百万元"
PERIOD = {"category_code": "cross_period", "cells": [FIRST, SECOND], "delta_million": "-234"}
SQL = {
    "category_code": "sql",
    "unit": "元",
    "source_record": {
        "value": "-12.35",
        "stock_code": "600001",
        "report_year": 2025,
        "report_period": "Q3",
        "source_path": "sample/report.pdf",
        "physical_page_1based": 9,
    },
}
SQL_TEXT = "600001公司2025年前三季度累计合并净利润 -12.35万元，即 -123,500 元。来源：report.pdf 第9页"


def test_source_proxy_is_separate_from_numeric_check() -> None:
    ref = {"category_code": "single_table", "cells": [FIRST], "turns": ["据《测试研报》查询"]}
    result = score_answer(ref, [ACTUAL + "。[1]"])
    assert result["status"] == "match" and result["numeric_match"] is True
    assert result["source_match"] is False
    assert score_answer(ref, [ACTUAL + "。来源：《测试研报》"])["source_match"] is True


@pytest.mark.parametrize("token", ["-1234百万元", "1234万元", "12345百万元", "0.1234百万元", "(1234)百万元"])
def test_number_sign_unit_and_boundaries(token: str) -> None:
    ref = {"category_code": "single_table", "cells": [FIRST]}
    assert score_answer(ref, [f"2024A 营业收入 {token}"])["status"] != "match"


def test_year_is_not_a_number_and_refusal_is_not_an_answer() -> None:
    ref = {"category_code": "single_table", "cells": [{**FIRST, "value": "2024"}]}
    assert score_answer(ref, ["2024A营业收入2024百万元"])["status"] == "match"
    for text in ["2024A营业收入未查到", "2024A营业收入无法确认，可能是2024百万元", "2024A营业收入单位为百万元"]:
        assert score_answer(ref, [text])["status"] != "match"


def test_period_requires_correct_binding_and_delta() -> None:
    answer = "；".join([ACTUAL, FORECAST, CHANGE])
    assert score_answer(PERIOD, [answer])["status"] == "match"
    for bad in [
        answer.replace("-234.00", "+234"),
        answer.replace(CHANGE, ""),
        answer.replace("2024A", "2023A"),
        answer.replace("实际", "预测"),
        answer.replace("2025E", "2025A"),
        answer.replace("1,234", "1000").replace("1000 百万元（预测）", "1234 百万元（预测）"),
    ]:
        assert score_answer(PERIOD, [bad])["status"] != "match"


def test_descriptive_parentheses_and_consistent_change_direction() -> None:
    answer = "；".join([
        "利润表2024A营业收入为1234百万元（实际值）",
        "利润表2025E营业收入为1000百万元（预测值）",
        "后列减前列=-234百万元，预计下降234百万元",
    ])
    assert score_answer(PERIOD, [answer])["status"] == "match"
    assert score_answer(PERIOD, [answer.replace("下降", "增长")])["status"] == "review"


def test_multi_turn_checks_each_turn_and_allows_repeated_first_value() -> None:
    ref = {**PERIOD, "category_code": "multi_turn"}
    second = FORECAST + "；" + CHANGE
    assert score_answer(ref, [ACTUAL, second])["status"] == "match"
    assert score_answer(ref, [ACTUAL, ACTUAL + "；" + second])["status"] == "match"
    for answers in [[second, ACTUAL], ["无法确认", ACTUAL + "；" + second], [ACTUAL], [ACTUAL, FORECAST]]:
        assert score_answer(ref, answers)["status"] != "match"


def test_cross_table_requires_local_metric_and_table() -> None:
    asset = {**FIRST, "metric": "流动资产", "table": "资产负债表", "value": "47"}
    ref = {"category_code": "cross_table", "cells": [FIRST, asset]}
    answer = ACTUAL + "；资产负债表：2024A 流动资产 47 百万元"
    assert score_answer(ref, [answer])["status"] == "match"
    for bad in [answer.replace("流动资产", "其他流动资产"), answer.replace("资产负债表", "利润表")]:
        assert score_answer(ref, [bad])["status"] != "match"


def test_same_amount_is_not_evidence_for_another_row_or_table() -> None:
    capex = {**SECOND, "table": "现金流量表", "metric": "资本支出", "value": "-700"}
    ref = {"category_code": "insufficient_evidence", "cells": [capex], "forbidden_actual": "2025A"}
    answer = "不能确认实际值；2025E为预测列。现金流量表2025E资本支出为-700百万元。"
    assert score_answer(ref, [answer])["status"] == "match"
    for bad in [answer.replace("资本支出", "投资活动现金流净额"),
                answer.replace("现金流量表", "资产负债表"), answer.replace("-700", "700")]:
        assert score_answer(ref, [bad])["status"] != "match"


def test_markdown_section_binds_period_metric_and_unit_without_crossing_headers() -> None:
    asset = {**FIRST, "metric": "流动资产", "table": "资产负债表", "value": "47"}
    ref = {"category_code": "cross_table", "cells": [FIRST, asset]}
    text = ("### 1. 利润表：营业收入\n数值：1234。\n\n* 单位：百万元\n年份属性：2024A（实际）\n"
            "### 2. 资产负债表：流动资产\n对应期间：2024A\n数值：47\n单位：百万元")
    assert score_answer(ref, [text])["status"] == "match"
    for bad in [text.replace("对应期间：2024A", "对应期间：2025E"),
                text.replace("资产负债表", "利润表"), text.replace("47\n单位：百万元", "47\n单位：万元"),
                text.replace("年份属性：2024A（实际）", ""), text.replace("营业收入", "营业利润")]:
        assert score_answer(ref, [bad])["status"] != "match"


def test_matching_repeated_amount_does_not_hide_a_conflicting_year() -> None:
    ref = {"category_code": "single_table", "cells": [SECOND]}
    text = FORECAST + "。2025年预测（2025E）的营业收入为1000百万元。"
    assert score_answer(ref, [text])["status"] == "match"
    assert score_answer(ref, [text.replace("2025年", "2024年")])["status"] != "match"
    assert score_answer(ref, [text.replace("1000百万元", "1000万元")])["status"] != "match"


def test_sql_needs_original_and_conversion_and_exact_visible_page() -> None:
    result = score_answer(SQL, [SQL_TEXT])
    assert result["status"] == "match" and result["source_match"] is True
    assert score_answer(SQL, [SQL_TEXT.replace("9页", "19页")])["source_match"] is False
    assert score_answer({**SQL, "unit": "万元"}, [SQL_TEXT.split("，")[0]])["status"] == "match"
    assert score_answer(SQL, [SQL_TEXT + "合并净利润（非归母净利润）"])["status"] == "match"
    assert score_answer(SQL, [SQL_TEXT + "实际口径为归母净利润。"])["status"] != "match"


@pytest.mark.parametrize(
    "old,new",
    [("前三季度", "第三季度"), ("2025年", "2024年"), ("合并", "归母"), ("-12.35", "12.35"),
     ("-123,500", "-12,350"), ("600001", "600002"), ("-12.35万元", "")],
)
def test_sql_wrong_scope_or_amount(old: str, new: str) -> None:
    assert score_answer(SQL, [SQL_TEXT.replace(old, new)])["status"] != "match"


def test_insufficient_evidence_needs_reason_and_must_not_assert_actual() -> None:
    ref = {"category_code": "insufficient_evidence", "cells": [SECOND], "forbidden_actual": "2025A"}
    refusal = "仅凭本表无法确认实际值；2025E为预测列。"
    result = score_answer(ref, [refusal])
    assert result["status"] == "match" and result["numeric_match"] is None
    for text in ["没有数据", FORECAST, refusal + "实际值为1000百万元", refusal + "2025A=1000百万元",
                 refusal.replace("2025E", "2024E"), refusal + "其他来源也未披露"]:
        assert score_answer(ref, [text])["status"] != "match"


def test_separate_unit_line_and_wrong_financial_scope() -> None:
    ref = {"category_code": "single_table", "cells": [SECOND]}
    answer = "* **2025E 营业收入**：1000\n* **单位**：百万元\n* 性质：预测"
    assert score_answer(ref, [answer])["status"] == "match"
    assert score_answer(ref, [answer.replace("百万元", "万元")])["status"] == "miss"
    assert score_answer(ref, ["抱歉，库内暂未收录该指标"])["status"] == "miss"
    assert score_answer(SQL, ["仅查到14.32万元，不能认证合并口径"])["numeric_match"] is False


def test_all_tables_and_unmapped_slots() -> None:
    from eval.expanded import retrieval_scores

    targets = {"a": ["foo", "bar"], "b": ["baz"]}
    report = retrieval_scores({"a": [None] + ["foo"] * 9 + ["bar"], "b": ["baz"]}, targets)
    assert report["hit@10"] == 1 and report["mrr@10"] == .75
    assert report["all@10"] == .5 and report["cross_all_count"] == 0
    with pytest.raises(ValueError):
        retrieval_scores({"a": []}, targets)


def test_paired_tasks_keep_gold_private_and_require_both_answers() -> None:
    from eval.expanded import build_pairs

    rows = {'s': {'turns': ['查合并净利润']}, 'r': {'turns': ['查营业收入']}}
    refs = {'s': {**SQL, 'expected': '财务私有值'},
            'r': {'category_code': 'single_table', 'cells': [FIRST], 'expected': '研报私有值'}}
    public, private = build_pairs(rows, refs, 1)
    assert '私有值' not in str(public)
    ref = next(iter(private.values()))
    assert score_answer(ref, ['财务数据库：只有数据\n研报检索：' + ACTUAL])['status'] != 'match'
    assert score_answer(ref, ['财务数据库：12万元\n研报检索：' + ACTUAL])['status'] == 'miss'
    assert score_answer(
        ref,
        ['### 财务工具结果\n12.35万元\n### 研报检索\n' + ACTUAL],
    )['status'] == 'miss'
    answer = '### 财务工具结果\n' + SQL_TEXT + '。### 研报检索\n' + ACTUAL
    assert score_answer(ref, [answer])['status'] == 'match'
    assert score_answer(ref, [answer + '\n研报检索：其他答案'])['status'] == 'review'
    assert score_answer(ref, ['研报检索：' + ACTUAL + '\n财务数据库：' + SQL_TEXT])['status'] == 'review'
    assert score_answer(ref, ['财务数据库：' + ACTUAL + '\n研报检索：' + SQL_TEXT])['status'] != 'match'
    with pytest.raises(ValueError):
        build_pairs(rows, refs, 2)


def test_financial_execution_needs_uncached_trace_bound_to_answer() -> None:
    from eval.expanded import _execution_ok, _financial_trace

    question = '查财务数据库，600001公司2025年累计合并净利润'
    body = '原值 25 万元，来源 a.pdf 第3页'
    fact = {'field': 'net_profit', 'raw_value': '25',
            'source_verification': {'source_file': 'a.pdf', 'physical_page_1based': 3}}
    contract = {'version': 'money_facts_v1', 'facts': [fact], 'stock_code': '600001', 'year': 2025}
    event = {'stage': 'planner._run_financial', 'status': 'completed', 'input': {'args': [question]},
             'output': {'content': body, 'calculation_contract': contract}}
    row = {'arm': 'A3', 'planner': 'LangGraphMultiAgentPlanner', 'status': 'completed', 'calls': [],
           'answers': [body], 'turns': [question], 'financial_trace': _financial_trace([event]),
           'config': {'QUERY_CACHE_ENABLED': False, 'SEMANTIC_CACHE_ENABLED': False}}
    assert _execution_ok(row)
    assert not _execution_ok({**row, 'answers': ['其他答案']})
    assert not _execution_ok({**row, 'financial_trace': None})
    assert not _execution_ok({**row, 'calls': [{'status': 503}]})
    assert not _execution_ok({**row, 'config': {**row['config'], 'QUERY_CACHE_ENABLED': True}})
    assert _financial_trace([event, event]) is None
    fact['source_verification'] = {}
    assert not _execution_ok(row)
