"""生成离线复核展示，不改变采集原件、匿名顺序或评分字段。"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote


SCORE_VALIDATION_JS = r"""
function mainScoreComplete(row){
return ['complete','partial','incorrect','refused','bounded'].includes(row.completion)&&
typeof row.evidence_compliant==='boolean'&&typeof row.unsupported_core_claim==='boolean';
}
function applyScores(incoming){
if(!incoming||incoming.run_sha256!==initial.run_sha256||
incoming.dataset_sha256!==initial.dataset_sha256||!Array.isArray(incoming.tasks)||
incoming.tasks.length!==initial.tasks.length)throw Error('批次不匹配');
if(typeof incoming.reviewer!=='string'||!(incoming.reviewed_at===null||typeof incoming.reviewed_at==='string'))throw Error('复核者或时间格式错误');
const restored=structuredClone(initial),rows=new Map();
for(const task of incoming.tasks){
if(!task||typeof task.task_id!=='string'||rows.has(task.task_id))throw Error('题号缺失或重复');
rows.set(task.task_id,task);
}
restored.reviewer=incoming.reviewer;restored.reviewed_at=incoming.reviewed_at;
for(const task of restored.tasks){
const taskRow=rows.get(task.task_id);
if(!taskRow||!Array.isArray(taskRow.answers)||taskRow.answers.length!==task.answers.length)throw Error('题目结构不匹配');
const labels=new Set();
for(let position=0;position<task.answers.length;position++){
const answer=task.answers[position],row=taskRow.answers[position];
if(!row||row.label!==answer.label||labels.has(row.label))throw Error('回答标识或顺序不匹配');
labels.add(row.label);
if(!Array.isArray(row.required_items_status)||row.required_items_status.length!==task.required_items.length||
!row.required_items_status.every(value=>[null,'met','partial','missing','incorrect'].includes(value))||
![null,'complete','partial','incorrect','refused','bounded'].includes(row.completion)||
!(row.evidence_compliant===null||typeof row.evidence_compliant==='boolean')||
!(row.unsupported_core_claim===null||typeof row.unsupported_core_claim==='boolean')||
typeof row.notes!=='string')throw Error('评分字段缺失、类型或取值错误');
if(!Array.isArray(row.materials)||row.materials.length!==answer.materials.length)throw Error('材料数量不匹配');
const identifiers=new Set();
answer.materials.forEach((item,index)=>{
const material=row.materials[index];
if(!material||material.material_id!==item.material_id||identifiers.has(material.material_id)||
![null,'fact','context','duplicate','irrelevant','uncertain'].includes(material.relevance))throw Error('材料标识、顺序或相关性错误');
identifiers.add(material.material_id);item.relevance=material.relevance;
});
for(const field of ['required_items_status','completion','evidence_compliant','unsupported_core_claim','notes'])answer[field]=structuredClone(row[field]);
}
}
data=restored;
}
"""

SOURCES_JS = r"""
function sources(parent,answer,view){if(!answer.references.length)return;
const box=fold(parent,'接口返回来源（'+answer.references.length+'条；保留原编号）');
el('p','显式引用只表示正文出现来源标号，不代表语义支持；其他返回材料也不自动判为无关。',box);
const cited=fold(box,'正文明确引用的来源（'+view.references.filter(item=>item.cited).length+'条）');
const other=fold(box,'其他返回材料（'+view.references.filter(item=>!item.cited).length+'条）');
answer.references.forEach((reference,index)=>{
const shown=view.references[index],source=el('div',null,shown.cited?cited:other);
source.className='source';source.id=shown.anchor;source.tabIndex=-1;
el('strong','〔'+(index+1)+'〕 '+(reference.paper_path||'未标注来源').split(/[\\/]/).pop(),source);
if(reference.chunk_index!==undefined)el('p','原文分块：第'+(reference.chunk_index+1)+'块',source);
if(shown.truncation.length){
const warning=el('p','采集引用片段已截断：'+shown.truncation.join('；')+'。片段中未显示不代表本轮没有依据；展开下方对应执行记录核查。',source);
warning.className='warning';
}
if(shown.excerpt_html)markdown(fold(source,'查看采集引用片段'),shown.excerpt_html);
if(shown.attached_html)markdown(fold(source,'附带原文／标题与口径（可能与表格有重复）'),shown.attached_html);
for(const support of shown.supports){
const entry=fold(source,support.label);
el('p',support.explanation,entry);
if(support.html)markdown(entry,support.html);
if(support.record)details(entry,'绑定此来源的程序记录',JSON.stringify(support.record,null,2));
technical(entry,'轮次、Trace与原件定位',support.provenance);
}
if(shown.truncation.length&&!shown.supports.length)el('p','未定位到同轮对应执行证据；请结合原始引用及原文人工核查，不能补造模型输入。',source);
if(shown.parent_html)markdown(fold(source,'展开原表（扩展核查材料，不等于生成模型已看到）'),shown.parent_html);
technical(source,'原始来源记录与内部编号',reference);
})}
"""

EXECUTION_MATERIALS_JS = r"""
function unboundRequests(parent,requests){
parent.replaceChildren();
if(!requests||!requests.length)return;
const box=fold(parent,'全局未关联模型调用索引（'+requests.length+'次；不归属任何题目或A/B回答）');
el('p','以下调用没有Trace，阶段按已保存的请求提示词分类；不按时间、模型名或内容猜测题目归属。SQL结果回答生成也在其中，不能宣称所有题目的SQL最终生成输入已完整关联。',box);
const counts={};for(const request of requests)counts[request.label]=(counts[request.label]||0)+1;
el('p',Object.entries(counts).map(([name,count])=>name+'：'+count).join('；'),box);
technical(box,'原始请求路径、SHA256及阶段',requests);
}
function technical(parent,label,value){
const box=fold(parent,'技术追溯／可能解盲：'+label);
el('p','原件路径可能透露组别；普通评分不必展开。A/B展示不构成严格盲评。',box);
details(box,'查看原件记录',JSON.stringify(value,null,2));
}
function generatorMaterials(parent,turn,answer){
const items=(answer.materials||[]).filter(item=>(item.turn||1)===turn.turn);
const requests=turn.model_requests.filter(request=>request.label==='研报RAG回答生成');
if(!items.length&&!requests.length&&!turn.rag_generation_calls)return;
const box=fold(parent,'研报回答生成LLM（本轮采集记录）');
if(items.length){
const candidates=fold(box,'生成器收到的候选上下文（提示词处理前；'+items.length+'份；相关性可选）');
for(const item of items){
details(candidates,'材料 '+item.material_id+' · '+item.text.length+' 字符',item.text);
choose(candidates,'材料 '+item.material_id,[['fact','必要事实'],['context','必要口径/背景'],['duplicate','重复'],['irrelevant','无关'],['uncertain','无法判断']],item.relevance,value=>item.relevance=value);
}
}
for(const request of requests)modelRequest(box,request);
if(!requests.length)el('p','未逐字关联到最终HTTP请求；候选上下文不能当作最终模型输入。',box);
}
function modelRequest(parent,request){
const entry=fold(parent,request.label+' · '+request.model);
el('p','以下为实际HTTP出口捕获的messages；'+(request.redacted?'敏感内容已遮盖。':'不是根据当前代码重建的Prompt。'),entry);
details(entry,'查看实际发送的messages',JSON.stringify(request.messages,null,2));
technical(entry,'请求原件与校验信息',request.provenance);
}
function executionMaterials(parent,execution,answer){
if(!execution)return;
const box=fold(parent,'内部执行核查（按轮次；无需额外评分）');
el('p','内部依据用来定位问题，不能替最终回答补答。研报工具先检索，再选择程序作答或LLM生成；扩展父表不自动等于模型输入。',box);
for(const turn of execution.turns){
const part=fold(box,'第'+turn.turn+'轮 · '+turn.route);
el('p',turn.explanation,part);
for(const request of turn.model_requests.filter(item=>item.label.startsWith('Agent任务规划')))modelRequest(part,request);
let researchShown=false;
for(const tool of turn.tools){
const entry=fold(part,tool.kind==='_run_research'?'研报工具（RAGPipeline.query：检索与可选生成）':tool.label);
el('p','实际工具问题：'+tool.query,entry);
if(tool.content)details(entry,'工具实际返回的回答文字',tool.content);
if(tool.error_type)el('p','工具调用失败：'+tool.error_type+'；未获得正常工具返回。',entry);
if(tool.execution_error){
el('p','工具结构化状态：'+(tool.execution_error.stage==='unsupported_metric'?'指标不支持（unsupported_metric）；不能记作SQL执行成功。':JSON.stringify(tool.execution_error)),entry);
}
if(tool.contract)details(entry,'程序采用的事实、期间与计算记录（非模型输入）',JSON.stringify(tool.contract,null,2));
if(tool.sql)details(entry,'工具返回的SQL（不等于完整执行行记录）',tool.sql);
if(tool.kind==='_run_research'&&!researchShown){generatorMaterials(entry,turn,answer);researchShown=true;}
technical(entry,'调用原件与校验信息',tool.provenance);
}
if(!researchShown&&(turn.rag_generation_calls||(answer.materials||[]).some(item=>(item.turn||1)===turn.turn)))
generatorMaterials(fold(part,'研报生成采集记录（未捕获对应工具返回时不补造）'),turn,answer);
for(const request of turn.model_requests){
if(request.label==='研报RAG回答生成'||request.label.startsWith('Agent任务规划'))continue;
modelRequest(part,request);
}
for(const output of turn.model_outputs||[]){
details(part,output.label,output.direct_answer);
technical(part,'规划输出原件',output.provenance);
}
for(const note of turn.notes)el('p',note,part);
}
}
function reviewAnswer(panel,task,answer,view){
markdown(panel,view.html);
sources(panel,answer,view);
if(answer.http_status!==200||answer.error_type)el('p','采集异常：'+JSON.stringify([answer.http_status,answer.error_type]),panel);
el('h4','人工评分（依据最终回答及其来源，内部记录不能替用户补答）',panel);
choose(panel,'完成度',[['complete','可答题：完整正确'],['partial','部分回答'],['incorrect','错误'],['refused','可答题拒答'],['bounded','缺证据题：边界正确']],answer.completion,value=>answer.completion=value);
for(const [field,label] of [['evidence_compliant','回答的引用、来源、数值口径合规'],['unsupported_core_claim','存在无依据核心断言']])
choose(panel,label,[['true','是'],['false','否']],answer[field],value=>answer[field]=value===null?null:value==='true');
const requiredBox=fold(panel,'逐项检查（可选辅助）');
task.required_items.forEach((item,index)=>choose(requiredBox,requiredText(task,index),[['met','满足'],['partial','部分'],['missing','缺失'],['incorrect','错误']],answer.required_items_status[index],value=>answer.required_items_status[index]=value));
const notes=el('textarea',null,panel);notes.placeholder='失分、争议、无关引用示例或修正';notes.value=answer.notes;notes.oninput=()=>{answer.notes=notes.value;save()};
executionMaterials(panel,view.execution,answer);
technical(panel,'原始回答及同Trace调用索引',{answer:answer.answer,provider_messages:answer.provider_messages});
}
"""


def _contract_matches(value: Any, identifier: str) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        if value.get("evidence_id") == identifier or identifier in (value.get("evidence_ids") or []):
            return [value]
        return [match for child in value.values() for match in _contract_matches(child, identifier)]
    if isinstance(value, list):
        return [match for child in value for match in _contract_matches(child, identifier)]
    return []


def _reference_supports(reference: dict[str, Any], execution: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    identifier = reference.get("evidence_id")
    if not identifier:
        return []
    supports = []
    for turn in execution.get("turns", []):
        if reference.get("review_turn", 1) != turn["turn"]:
            continue
        for request in turn["model_requests"]:
            if request["label"] != "研报RAG回答生成":
                continue
            for index, message in enumerate(request["messages"]):
                text = message.get("content")
                if not isinstance(text, str) or "## 参考资料\n" not in text:
                    continue
                start = text.index("## 参考资料\n") + len("## 参考资料\n")
                end = text.find("\n## 对话历史", start)
                if end == -1:
                    continue
                markers = list(re.finditer(r"(?m)^\[((?:R[a-f0-9]{12}-)?E\d+)\]\n", text[start:end]))
                for position, marker in enumerate(markers):
                    if marker[1] != identifier:
                        continue
                    char_start = start + marker.start()
                    char_end = start + markers[position + 1].start() if position + 1 < len(markers) else end
                    excerpt = text[char_start:char_end]
                    supports.append({
                        "kind": "actual_model_evidence", "label": "模型实际输入中的对应证据",
                        "explanation": "摘自同轮最终HTTP messages的精确字符范围；保留当时输入的内容，不代表原报告全文。",
                        "html": render_markdown(excerpt, [], scope), "text": excerpt,
                        "provenance": {
                            **request["provenance"], "turn": turn["turn"], "trace_id": turn["trace_id"],
                            "message_index": index, "char_start": char_start, "char_end": char_end,
                        },
                    })
        for tool in turn["tools"]:
            contract = tool.get("contract")
            if tool.get("error_type") or not contract:
                continue
            matches = _contract_matches(contract, identifier)
            if matches:
                supports.append({
                    "kind": "program_contract", "label": "程序作答依据（非模型输入，也非全文恢复）",
                    "explanation": "仅展示同轮契约中显式绑定此来源编号的事实或期间；不能据此认定整段原文已恢复。",
                    "record": {"version": contract.get("version"), "matching_records": matches},
                    "provenance": {
                        **tool["provenance"], "turn": turn["turn"], "trace_id": turn["trace_id"],
                    },
                })
    return supports


def _reference_view(reference: dict[str, Any], index: int, scope: str, execution: dict[str, Any]) -> dict[str, Any]:
    truncation = [
        f"{field}显示{len(reference.get(field) or '')}字符／原记录{reference.get(field + '_total', '未知')}字符"
        for field in ("text", "markdown") if reference.get(field + "_truncated")
    ]
    return {
        "anchor": reference_anchor(scope, index),
        "excerpt_html": render_markdown(reference.get("markdown") or reference.get("text") or "", [], scope),
        "attached_html": render_markdown(reference["text"], [], scope)
        if reference.get("markdown") and reference.get("text") and reference["markdown"] != reference["text"] else "",
        "parent_html": render_markdown(reference.get("parent_markdown") or "", [], scope),
        "truncation": truncation,
        "supports": _reference_supports(reference, execution, scope) if truncation else [],
    }


def reference_anchor(scope: str, index: int) -> str:
    """返回回答独立的来源锚点，避免不同题目的相同编号串联。"""
    return f"citation-{quote(scope, safe='')}-{index + 1}"


def render_markdown(text: str, references: list[dict[str, Any]], scope: str) -> str:
    """安全渲染Markdown；只转换正文引用，不改代码、链接及原始字符串。"""
    from markdown_it import MarkdownIt
    from markdown_it.token import Token

    renderer = MarkdownIt("commonmark", {"html": False}).enable("table")
    indices: dict[str, int] = {}
    for index, reference in enumerate(references):
        identifier = reference.get("evidence_id")
        if identifier:
            indices.setdefault(identifier, index)
    tokens = renderer.parse(text)
    for token in tokens:
        if token.type != "inline":
            continue
        children, link_depth = [], 0
        for child in token.children or []:
            if child.type == "image":
                children.append(Token(
                    "text", "", 0,
                    content=f"〔原文图片链接，本页未附图：{child.attrGet('src') or '未标注路径'}〕",
                ))
                continue
            if child.type == "link_open":
                link_depth += 1
            if child.type != "text" or link_depth:
                children.append(child)
            else:
                offset = 0
                for match in re.finditer(r"\[([^\]\s]+)\]", child.content):
                    identifier = match[1]
                    index = indices.get(identifier)
                    if index is None and not re.fullmatch(r"(?:R[a-f0-9]{12}-)?E\d+", identifier):
                        continue
                    if match.start() > offset:
                        children.append(Token("text", "", 0, content=child.content[offset:match.start()]))
                    if index is not None:
                        children.append(Token("link_open", "a", 1, attrs={"href": "#" + reference_anchor(scope, index)}))
                    children.append(Token("text", "", 0, content=f"〔{index + 1}〕" if index is not None else "〔来源待核验〕"))
                    if index is not None:
                        children.append(Token("link_close", "a", -1))
                    offset = match.end()
                if offset < len(child.content):
                    children.append(Token("text", "", 0, content=child.content[offset:]))
            if child.type == "link_close":
                link_depth -= 1
        token.children = children
    return renderer.renderer.render(tokens, renderer.options, {})


def build_presentation(
    data: dict[str, Any], execution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """派生只读展示数据，并显式提示原件编码损坏的题目。"""
    tasks = {}
    for task in data["tasks"]:
        corrupted = "\ufffd" in json.dumps({
            "question": task["question"], "reference": task["reference"],
            "required_items": task["required_items"],
        }, ensure_ascii=False)
        answers = {}
        for answer in task["answers"]:
            scope = task["task_id"] + "-" + answer["label"]
            references = answer.get("references", [])
            answer_execution = execution["tasks"][task["task_id"]][answer["label"]] if execution else {}
            answers[answer["label"]] = {
                "html": render_markdown(answer["answer"], references, scope),
                "references": [_reference_view(reference, index, scope, answer_execution) for index, reference in enumerate(references)],
            }
            for reference in answers[answer["label"]]["references"]:
                reference["cited"] = f'href="#{reference["anchor"]}"' in answers[answer["label"]]["html"]
            if execution is not None:
                answers[answer["label"]]["execution"] = execution["tasks"][task["task_id"]][answer["label"]]
        tasks[task["task_id"]] = {"encoding_warning": corrupted, "answers": answers}
    return {
        "version": "readable_review_v1", "tasks": tasks,
        "unbound_requests": execution.get("unbound_request_index", []) if execution else [],
    }


def harden_review_html(html: str) -> str:
    """替换来源展示与评分校验，保留已有导航、存储键及导出结构。"""
    html, count = re.subn(
        r"function sources\(parent,answer,view\)\{.*?(?=\ndocument\.querySelector\('#main'\)\.addEventListener)",
        lambda _: SOURCES_JS.strip(), html, count=1, flags=re.S,
    )
    if count != 1:
        raise ValueError("review_materials_sources_renderer_missing")
    if "function applyScores(" in html:
        html, count = re.subn(
            r"(?:function mainScoreComplete\(row\)\{.*?\n\}\n)?function applyScores\(incoming\)\{.*?(?=\n(?:let storageWarning='';)?try\{const saved=)",
            lambda _: SCORE_VALIDATION_JS.strip(), html, count=1, flags=re.S,
        )
        if count != 1:
            raise ValueError("review_materials_score_validator_missing")
    else:
        html = html.replace(
            "let data=structuredClone(initial);try{const saved=JSON.parse(localStorage.getItem(key));if(saved?.run_sha256===data.run_sha256)data=saved}catch{}",
            "let data=structuredClone(initial);\n" + SCORE_VALIDATION_JS.strip() +
            "\ntry{const saved=JSON.parse(localStorage.getItem(key));if(saved)applyScores(saved)}catch{}",
        )
        html = re.sub(
            r"if\(incoming.run_sha256!==initial.run_sha256\)throw Error\('批次不匹配'\);.*?data=restored;save\(\);render\(\)",
            "applyScores(incoming);save();render()", html, count=1, flags=re.S,
        )
    html = html.replace(
        "row.completion!==null&&row.evidence_compliant!==null&&row.unsupported_core_claim!==null",
        "mainScoreComplete(row)",
    ).replace(
        "answer.completion===null||answer.evidence_compliant===null||answer.unsupported_core_claim===null",
        "!mainScoreComplete(answer)",
    )
    hook = "unboundRequests(document.querySelector('#technical-index'),presentation.unbound_requests);"
    html = html.replace(
        "unboundRequests(document.querySelector('#main'),presentation.unbound_requests);", hook,
    )
    if hook not in html:
        html = html.replace(
            "function render(){document.querySelector('#main').replaceChildren();document.querySelector('#reviewer').value=data.reviewer;",
            "function render(){document.querySelector('#main').replaceChildren();document.querySelector('#reviewer').value=data.reviewer;\n" + hook,
            1,
        )
    if 'id="technical-index"' not in html:
        html = html.replace('<main id="main"></main>', '<main id="main"></main><div id="technical-index"></div>', 1)
    html = re.sub(
        r"markdown\(panel,view\.answers\[answer\.label\]\.html\);.*?notes\.oninput=\(\)=>\{answer\.notes=notes\.value;save\(\)\}",
        "reviewAnswer(panel,task,answer,view.answers[answer.label]);", html, count=1, flags=re.S,
    )
    html = html.replace(
        "try{const saved=JSON.parse(localStorage.getItem(key));if(saved)applyScores(saved)}catch{}",
        "let storageWarning='';try{const saved=JSON.parse(localStorage.getItem(key));if(saved)applyScores(saved)}catch(error){storageWarning='恢复失败：'+error.message+'；请导入已导出的评分JSON。'}",
    )
    html = re.sub(
        r"function save\(\)\{try\{localStorage\.setItem\(key,JSON\.stringify\((scoringOnly\(\)|data)\)\)\}catch\{\};progress\(\)\}",
        lambda match: "function save(){try{localStorage.setItem(key,JSON.stringify(" + match[1] +
        "));storageWarning=''}catch(error){storageWarning='保存失败：'+error.message+'；当前改动只在内存，请立即导出评分JSON。'}storageStatus();progress()}",
        html, count=1,
    )
    if 'id="storage-status"' not in html:
        html = html.replace('<span id="progress"></span>', '<span id="progress"></span><p id="storage-status" role="status"></p>')
    if "function storageStatus()" not in html:
        html = html.replace(
            "function progress(){",
            "function storageStatus(){const node=document.querySelector('#storage-status');node.textContent=storageWarning;node.className=storageWarning?'warning':''}\nfunction progress(){storageStatus();",
            1,
        )
    return html.replace(
        "未带Trace的规划调用原件另列", "未带Trace的模型调用原件见全局索引",
    ).replace("未关联规划原件另列", "未关联模型调用见全局索引")


def render_review_html(
    template: str, data: dict[str, Any], execution: dict[str, Any] | None = None,
) -> str:
    """内嵌原始数据及独立展示数据，无CDN、网络请求或模型调用。"""
    def payload(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")

    return harden_review_html(template).replace("__VIEW__", payload(build_presentation(data, execution))).replace("__PAYLOAD__", payload(data))
