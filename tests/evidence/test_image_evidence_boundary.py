"""图片自动说明、原文与像素的边界；全部使用合成数据和离线入口。"""

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from chains.rag_chain import create_rag_chain, format_docs
from prompts.rag import build_prompt


def test_direct_generation_preserves_original_values_but_removes_auto_description() -> None:
    """直接调用生成器同源Prompt时也不能把旧说明作为引用正文。"""
    contexts = [
        "[E1]\n报告正文：2024A营业收入12.34亿元。\n\n"
        "**图表说明：** 图中有999.98亿元，统计期为2099年。\n\n"
        "图表1：收入走势\n![](images/unavailable.jpg)\n\n"
        "| 年份 | 营业收入 |\n| 2024A | 12.34亿元 |",
    ]
    original = contexts[0]
    prompt = build_prompt("报告收入是多少？", contexts)
    assert "999.98" not in prompt and "2099年" not in prompt
    assert "12.34亿元" in prompt and "| 2024A |" in prompt
    assert "图表1：收入走势" in prompt and "images/unavailable.jpg" in prompt
    assert "[E1]" in prompt
    assert "不代表已读取原图像素" in prompt
    assert contexts == [original]


def test_description_is_removed_before_context_budget_is_consumed() -> None:
    """大量自动说明不能挤掉随后仍在原文字数预算内的真实事实。"""
    contexts = ["**图表说明：** " + "未经核验" * 70000, "真实原文：收入56.78亿元。"]
    prompt = build_prompt("收入是多少？", contexts)
    assert "56.78亿元" in prompt and "未经核验" not in prompt


def test_lcel_formatter_drops_description_only_documents() -> None:
    """只有自动说明的Document不作为可回答的原文。"""
    assert format_docs([Document(page_content="**图表说明：** 自动估读777.7%。")]) == "未找到相关内容"
    mixed = Document(page_content="原文收入23.45亿元。\n\n**表格说明：** 自动推算777.7%。")
    assert format_docs([mixed]) == "原文收入23.45亿元。"
    assert "777.7" in mixed.page_content


def test_lcel_actual_chain_passes_cleaned_context_to_model(monkeypatch) -> None:
    """执行真实LCEL组装，模型被离线Runnable替代，并检查其实际收到的Prompt。"""
    from chains import rag_chain

    observed = []
    model = RunnableLambda(lambda value: observed.append(value.to_string()) or "离线回答")
    config = type("OfflineConfig", (), {"get_chat_model": lambda self: model})()
    monkeypatch.setattr(rag_chain, "get_config", lambda: config)
    retrieved_questions = []
    document = Document(
        page_content="原文利润34.56亿元。\n\n**图表说明：** 自动估读888.88亿元。",
    )
    retriever = RunnableLambda(
        lambda question: retrieved_questions.append(question) or [document],
    )
    assert create_rag_chain(retriever).invoke({"question": "利润是多少？"}) == "离线回答"
    assert retrieved_questions == ["利润是多少？"]
    assert "34.56亿元" in observed[0] and "888.88" not in observed[0]


def test_plain_original_caption_and_source_conflict_are_kept() -> None:
    """未经自动说明标记的真实原文不按关键词删除，来源冲突也不替用户裁决。"""
    context = "原文图表说明及注：标题写上证指数，图例写沪深300。\n原表：净利润-1.23亿元。"
    prompt = build_prompt("指数和利润是什么？", [context])
    assert context in prompt
    assert "不能自行认定二者同义" in prompt
