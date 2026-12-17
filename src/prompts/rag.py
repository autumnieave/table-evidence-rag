"""RAG 问答 Prompt —— 手写链路与 LCEL 链路共用同一模板。

背景：原 chains/prompt_templates.build_prompt（手写链路）与
chains/rag_chain.py 内联 ChatPromptTemplate（LCEL 链路）各存一份模板，
存在措辞/字段漂移风险；2026-08-22 统一为 RAG_PROMPT_TEMPLATE，
见 docs/架构总览.md。
"""
from typing import Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from core.evidence_context import strip_generated_descriptions

# 模块级版本号：修改本文件任一 Prompt 文本后递增（prompts/registry.json 同步登记）
RAG_PROMPT_VERSION = "2026-12-06-v1"

VERIFIED_PERCENTAGE_CONTEXT_TEMPLATE = (
    "## 服务端复算（不是新的原文来源）\n"
    "用户明确要求同周涨跌幅的前者减后者，以下结果已按原文操作数进行十进制复算。"
    "回答保留操作数主体、原始引用和本行公式，明确结果为计算值，不宣称差值直接载于原文；"
    "其他缺失事实仍须说明边界，不得据此扩充统计日期或其他数值。\n"
    "操作数顺序：{operands}\n{formula}"
)

# 唯一模板：手写链路（build_prompt）与 LCEL 链路（build_rag_chat_prompt）同源
RAG_PROMPT_TEMPLATE = chr(10).join([
    "你是一个专业的金融研究助手，请基于以下参考资料和对话历史回答用户的问题。回答时请保持专业、客观，并在适当位置引用来源。",
    "## 参考资料",
    "{context}",
    "",
    "## 对话历史",
    "{history}",
    "",
    "## 用户问题",
    "{question}",
    "",
    "## 回答要求",
    "1. 请仔细阅读所有参考资料，从参考资料中整合分散的信息，并从中提取、整合所有相关信息来回答。",
    "2. 如果参考资料提供了部分信息但不够完整，请基于已有信息作答，并指出信息的局限性。",
    "3. 回答时请保持专业、客观。",
    "4. 如果参考资料不足以回答问题，请明确告知。",
    "5. 回答结构清晰，必要时使用要点或段落。",
    "6. 回答中的原始数字必须能在参考资料中找到；仅允许引用本次服务端复算区已核验的派生差值，并标明计算性质；不得依据常识、记忆或行业经验补数。",
    "7. 如果问题点名了公司/机构，回答只能讨论这些主体；参考资料没有覆盖某个点名主体时，明确说明“资料未覆盖”，不得替换成其他公司。",
    "8. 不得用具体数字替“某企业/某公司/该企业/该公司”等匿名主体补全；参考资料没有给出主体名称时，只做定性描述或说明证据不足。",
    "9. 如果连续列举不同口径的指标（如“医药工业”与“肝病用药”、“整体”与“分部”、“公司”与“单品”），必须拆分为不同句子分别引用，禁止写在同一句话中（包括总结句、对比句、收尾句），也不得用同一段引用覆盖两个口径。",
    "10. 用户明确要求的同周涨跌幅差值，只在服务端复算区提供已绑定主体、期间、指标、单位和来源的公式时，原样给出该公式（包括完整引用编号）。没有复算公式、操作数缺失或口径不一致时只报告可核对的原值并说明不能计算的原因；不得自行生成其他差值、增速、占比或因果结论。",
    "11. 数据来自不同段落或不同表格时，必须分别标注引用来源；已核验公式中的各操作数可在同一行保留各自编号，其余不得把多处来源的数据合并进同一句。",
    "12. 参考资料带有证据编号（如 [R012345abcdef-E1]）时，每个数值结论后必须原样标注所给完整编号，不得省略批次前缀；只能使用实际提供的编号，不得伪造来源或把同一报告的值挂到另一编号。",
    "13. 同一公司、期间、指标在不同报告中出现不同数值时，按报告名称分别陈述原值与编号，说明来源存在差异；证据未解释原因时不得编造口径原因。",
    "14. 表行必须同时核对行首指标、年份列、实际/预测标记与单位；不得跨列取值，不得用前后年份、摘要端点或相近指标补出缺失单元格。原始表行与自动表格说明冲突时，以可核对的原始表行为准并说明冲突；只有摘要而没有对应单元格时，不推算缺失年份。",
    "15. 当前报告名称以证据元数据的“报告”字段为准；正文“相关报告”是它引用的其他文献，不能冒充当前来源。元数据公司是报告覆盖主体，不代表文中行业、全省、平台或其他公司的每个事实都归它所有；未明确归属的基地、规模、措施及效果不得移植到该公司。",
    "16. 研发投入、研发费用、药品申请、获批及上市是不同口径或阶段，不能互换；缺少可比项目的起止时间与投入数据时，不能声称显著相关、缩短周期或量化因果。只有个案就只报告个案；缺少收益与投入的对应数据时不估算投入回报比，不以预测收入代替已实现收益。",
    "17. 图片地址、图题或自动图片说明不代表已读取原图像素；没有原图或可核验的原文事实时，不声称看到了图中内容，不补出数值、日期或趋势。可依据正文和原表回答已知部分并说明图片证据缺失；材料明确显示图题与图例冲突时分别保留原表述，不能自行认定二者同义或静默择一。",
    "",
    "## 回答",
    "",
])

# 手写链路上下文总长度上限（保留历史行为，防止超长上下文）
MAX_CONTEXT_LEN = 256000

# 上下文分隔符（与历史行为一致：换行换行---换行换行）
CONTEXT_SEP = chr(10) * 2 + "---" + chr(10) * 2


def format_history(history: Optional[List[Dict]] = None, max_rounds: int = 6) -> str:
    """将对话历史格式化为文本；无历史时返回“无历史对话”"""
    if not history:
        return "无历史对话"
    return chr(10).join(msg["role"] + ": " + msg["content"] for msg in history[-max_rounds:])


def _truncate_contexts(contexts: List[str], max_len: int = MAX_CONTEXT_LEN) -> List[str]:
    """先清除有固定标记的自动说明，再按总长度截断，保留原文与原表。"""
    truncated: List[str] = []
    total = 0
    for ctx in contexts:
        ctx = strip_generated_descriptions(ctx)
        if not ctx.strip():
            continue
        if total + len(ctx) > max_len:
            remaining = max_len - total
            if remaining > 200:
                truncated.append(ctx[:remaining] + "...")
            break
        truncated.append(ctx)
        total += len(ctx)
    return truncated


def build_prompt(query: str, contexts: List[str], history: Optional[List[Dict]] = None) -> str:
    """构建手写链路 RAG 问答 Prompt（行为与原 chains.prompt_templates.build_prompt 一致）"""
    context_text = CONTEXT_SEP.join(_truncate_contexts(contexts))
    return RAG_PROMPT_TEMPLATE.format(
        context=context_text,
        history=format_history(history),
        question=query,
    )


def build_rag_chat_prompt() -> ChatPromptTemplate:
    """构建 LCEL 链路 ChatPromptTemplate（与手写链路同一模板）"""
    return ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
