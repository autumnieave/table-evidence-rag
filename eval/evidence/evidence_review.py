"""离线生成六题匿名人评入口，实际模型输入与评分参考分开展示。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
from typing import Any

from eval.benchmark_assets import file_sha256
from eval.evidence.evidence_comparison import ARMS, ROOT, TASK_IDS
from eval.evidence.evidence_review_view import EXECUTION_MATERIALS_JS, build_presentation, render_review_html
from eval.pipeline.pipeline_benchmark import read_json, write_json


REVIEW_HTML = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>引用修复六题集中复核</title><style>
body{font:16px/1.65 system-ui;max-width:1450px;margin:24px auto;padding:0 20px;background:#f4f6f8}
section,.answer{background:white;border:1px solid #ccd5df;padding:18px;margin:16px 0;border-radius:8px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}
select,input,button{font:inherit;padding:6px;margin:6px}textarea{width:95%;min-height:70px}
.bar{position:sticky;top:0;background:#e5edf8;padding:12px;z-index:1}
.markdown{overflow-wrap:anywhere}.markdown table{border-collapse:collapse;display:block;overflow:auto}
.markdown th,.markdown td{border:1px solid #ccd5df;padding:5px 9px}.markdown pre{background:#f4f6f8;padding:10px}
.markdown a{color:#245eb5}.source{padding:10px;margin:8px 0;border:1px solid #ccd5df;border-radius:6px}
.source:focus{outline:2px solid #598ee2}.warning{background:#fff1d6;border:1px solid #c58b22;padding:12px}
summary{cursor:pointer;color:#355475}details{margin:8px 0}.requirement{padding:8px 0;border-bottom:1px solid #edf0f3}
@media(max-width:900px){.pair{display:block}}
</style><h1>6题 × 匿名A/B回答集中复核</h1>
<p>A/B逐题打乱，字母不固定代表同一组。完整性、证据合规分开评价；
漏答不自动记证据违规，引用标号存在也不等于语义支持。缺证据题应指出无法计算的边界，不能把合同预付款当已到账现金。</p>
<p>评分参考只供人评，未送模型。RAG生成器上下文是提示词处理前的入参，可能清除自动说明或截断；
最终模型输入以实际HTTP请求的messages为准。接口可展开的父表不自动等于模型输入。文字、表格及等价单位均接受，无额外展示要求。</p>
<p>材料按实际路径区分：程序作答依据、工具返回、模型输入。未带Trace的请求不猜测归属；未捕获输入不代表没有作答依据。</p>
<div class="bar">复核者代号<input id="reviewer"><button id="export">导出评分JSON</button>
<label>导入<input id="import" type="file" accept=".json"></label><span id="progress"></span></div>
<main id="main"></main><script id="payload" type="application/json">__PAYLOAD__</script>
<script id="presentation" type="application/json">__VIEW__</script><script>
__EXECUTION_MATERIALS_JS__
const initial=JSON.parse(document.querySelector('#payload').textContent),key='evidence-pair-'+initial.run_sha256;
const presentation=JSON.parse(document.querySelector('#presentation').textContent);
let data=structuredClone(initial);try{const saved=JSON.parse(localStorage.getItem(key));if(saved?.run_sha256===data.run_sha256)data=saved}catch{}
function el(tag,text,parent){const node=document.createElement(tag);if(text!==null)node.textContent=text;if(parent)parent.append(node);return node}
function save(){try{localStorage.setItem(key,JSON.stringify(data))}catch{};progress()}
function progress(){const rows=data.tasks.flatMap(task=>task.answers);document.querySelector('#progress').textContent=' 已填完 '+
rows.filter(row=>row.completion!==null&&row.evidence_compliant!==null&&row.unsupported_core_claim!==null&&row.required_items_status.every(value=>value!==null)&&row.materials.every(item=>item.relevance!==null)).length+'/'+rows.length+' 份'}
function choose(parent,label,options,current,change){const row=el('div',null,parent);row.className='requirement';el('span',label,row);const input=el('select',null,row);
for(const [value,text] of [['','待填写'],...options]){const option=el('option',text,input);option.value=value}input.value=current===null?'':String(current);
input.onchange=()=>{change(input.value===''?null:input.value);save()}}
function details(parent,label,text){const node=el('details',null,parent);el('summary',label,node);el('pre',text,node)}
function fold(parent,label){const node=el('details',null,parent);el('summary',label,node);return node}
function markdown(parent,html){const node=el('div',null,parent);node.className='markdown';node.innerHTML=html}
function readable(value){if(value===null||value===undefined)return '未设置';if(typeof value==='boolean')return value?'是':'否';
if(Array.isArray(value))return value.map(readable).join('；');if(typeof value==='object')return Object.entries(value).map(([name,item])=>(names[name]||name)+'：'+readable(item)).join('；');return String(value)}
const names={entity:'实体',period:'期间',metric:'指标',value:'数值',unit:'单位',period_type:'实际/预测',absolute_tolerance:'绝对容差',
description:'要求',requirement:'要求',kind:'类型',locator:'原文定位',relation:'关系',expected:'预期'};
function factText(fact){const kind={actual:'实际值',forecast:'预测值',estimate:'估计值'}[fact.period_type]||fact.period_type;
const tolerance=fact.absolute_tolerance===undefined?'':'；绝对容差≤'+fact.absolute_tolerance+(fact.unit==='%'?'个百分点':(fact.unit||''));
return [fact.fact_id,fact.entity,fact.period,fact.metric].filter(Boolean).join(' · ')+'：'+readable(fact.value)+(fact.unit||'')+
(kind?'（'+kind+'）':'')+tolerance}
function requiredText(task,index){const facts=task.reference.facts||[];if(index<facts.length)return factText(facts[index]);
const original=readable((task.reference.required_relations||[])[index-facts.length]??task.required_items[index]);
return original.includes('\ufffd')?'关系/边界要求 '+(index-facts.length+1)+'：原始说明编码损坏，暂缓评分':original}
function referenceGuide(parent,task,warning){const box=fold(parent,'评分参考、原文定位与边界（仅供人评）');
el('p','完整目标是否可答：'+readable(task.reference.answerable),box);
for(const fact of task.reference.facts||[]){el('p',factText(fact),box);for(const support of fact.support||[])if(support.locator)el('p','原文定位：'+support.locator,box)}
for(const [field,title] of [['required_relations','关系与边界'],['missing_requirements','缺失输入']]){
const values=task.reference[field]||[];if(values.length){el('h4',title,box);for(const value of values)el('p',warning&&readable(value).includes('\ufffd')?'原始文字编码损坏，暂缓评分。':readable(value),box)}}
details(box,'原始评分参考 JSON（追溯）',JSON.stringify(task.reference,null,2))}
function sources(parent,answer,view){if(!answer.references.length)return;
const box=fold(parent,'来源详情（'+answer.references.length+'条；父表可能未送模型）');
answer.references.forEach((reference,index)=>{const source=el('div',null,box);source.className='source';source.id=view.references[index].anchor;source.tabIndex=-1;
el('strong','〔'+(index+1)+'〕 '+(reference.paper_path||'未标注来源').split(/[\\/]/).pop(),source);
if(reference.chunk_index!==undefined)el('p','原文分块：第'+(reference.chunk_index+1)+'块',source);
if(view.references[index].excerpt_html)markdown(fold(source,'查看引用片段'),view.references[index].excerpt_html);
if(view.references[index].parent_html)markdown(fold(source,'展开原表（扩展核查材料，不等于生成模型已看到）'),view.references[index].parent_html);
details(source,'原始来源记录与内部编号',JSON.stringify(reference,null,2))})}
document.querySelector('#main').addEventListener('click',event=>{const link=event.target.closest('a[href^="#citation-"]');if(!link)return;
const source=document.getElementById(link.getAttribute('href').slice(1));if(!source)return;event.preventDefault();
for(let node=source.parentElement;node;node=node.parentElement)if(node.tagName==='DETAILS')node.open=true;
source.scrollIntoView({behavior:'smooth',block:'nearest'});source.focus({preventScroll:true})});
function render(){document.querySelector('#main').replaceChildren();document.querySelector('#reviewer').value=data.reviewer;
for(const task of data.tasks){const section=el('section',null,document.querySelector('#main'));const view=presentation.tasks[task.task_id];
el('h2',task.task_id,section);
if(view.encoding_warning){const warning=el('p','原件编码异常：本次实际请求题干和/或评分说明含乱码。本题暂不用于正式比较结论；保留已有评分，不代改原题，也未重新调用模型。',section);
warning.className='warning';details(section,'本次实际输入题干（原件）',task.question)}else el('p',task.question,section);
referenceGuide(section,task,view.encoding_warning);
const pair=el('div',null,section);pair.className='pair';
for(const answer of task.answers){const panel=el('div',null,pair);panel.className='answer';el('h3','回答 '+answer.label,panel);
markdown(panel,view.answers[answer.label].html);details(panel,'原始回答与内部引用编号',answer.answer);
if(answer.http_status!==200||answer.error_type)el('p','采集异常：'+JSON.stringify([answer.http_status,answer.error_type]),panel);
task.required_items.forEach((item,index)=>choose(panel,requiredText(task,index),[['met','满足'],['partial','部分'],['missing','缺失'],['incorrect','错误']],answer.required_items_status[index],value=>answer.required_items_status[index]=value));
choose(panel,'完成度',[['complete','可答题：完整正确'],['partial','部分回答'],['incorrect','错误'],['refused','可答题拒答'],['bounded','缺证据题：边界正确']],answer.completion,value=>answer.completion=value);
for(const [field,label] of [['evidence_compliant','回答的引用、来源、数值口径合规'],['unsupported_core_claim','存在无依据核心断言']])
choose(panel,label,[['true','是'],['false','否']],answer[field],value=>answer[field]=value===null?null:value==='true');
sources(panel,answer,view.answers[answer.label]);
executionMaterials(panel,view.answers[answer.label].execution);
el('h4','RAG生成器上下文（提示词处理前；相关性标签可选）',panel);
if(!answer.materials.length)el('p','未捕获RAG生成器上下文；请查看上方实际作答路径，不据此判断没有证据。',panel);
for(const item of answer.materials){details(panel,'材料 '+item.material_id+' · '+item.text.length+' 字符',item.text);
choose(panel,'材料 '+item.material_id,[['fact','必要事实'],['context','必要口径/背景'],['duplicate','重复'],['irrelevant','无关'],['uncertain','无法判断']],item.relevance,value=>item.relevance=value)}
details(panel,'Trace可关联的供应商messages（未关联规划原件另列；不作额外必评分项）',JSON.stringify(answer.provider_messages,null,2));
const notes=el('textarea',null,panel);notes.placeholder='失分、争议、无关引用示例或修正';notes.value=answer.notes;notes.oninput=()=>{answer.notes=notes.value;save()}
}}progress()}
document.querySelector('#reviewer').oninput=event=>{data.reviewer=event.target.value;save()};
document.querySelector('#export').onclick=()=>{data.reviewed_at=new Date().toISOString();save();const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
const anchor=el('a',null);anchor.href=URL.createObjectURL(blob);anchor.download='引用修复六题集中人工复核_20261207.json';anchor.click();setTimeout(()=>URL.revokeObjectURL(anchor.href),1000)};
document.querySelector('#import').onchange=async event=>{try{const incoming=JSON.parse(await event.target.files[0].text());
if(incoming.run_sha256!==initial.run_sha256)throw Error('批次不匹配');
const restored=structuredClone(initial);restored.reviewer=incoming.reviewer;restored.reviewed_at=incoming.reviewed_at;
restored.tasks.forEach((task,index)=>task.answers.forEach((answer,position)=>{const row=incoming.tasks[index]?.answers[position];
if(row?.label!==answer.label||row.required_items_status.length!==task.required_items.length||row.materials.length!==answer.materials.length)throw Error('回答结构不匹配');
for(const field of ['required_items_status','completion','evidence_compliant','unsupported_core_claim','notes'])answer[field]=row[field];
answer.materials.forEach((item,number)=>{item.relevance=row.materials[number].relevance})}));data=restored;save();render()}catch(error){alert(error.message)}};
render();</script></html>""".replace("__EXECUTION_MATERIALS_JS__", EXECUTION_MATERIALS_JS)


def prepare_review(run: Path, prepared_dir: Path, output: Path) -> dict[str, Any]:
    """绑定真实回答及实际调用，匿名打乱十二份回答；不代填人工评分。"""
    if output.exists():
        raise ValueError("evidence_review_output_exists")
    prepared = read_json(prepared_dir / "运行资格与比较协议.json")
    arm_order = tuple(prepared.get("arm_order", ARMS))
    records = [read_json(path) for path in sorted((run / "turns").glob("*.json"))]
    if len(records) != 12 or {(row["task_id"], row["arm"]) for row in records} != {(task, arm) for task in TASK_IDS for arm in arm_order}:
        raise ValueError("evidence_review_requires_twelve_original_answers")
    dataset_path = ROOT / "训练结果数据/评测计划_20261126/留出60题_人工审核金标_v1_20261128.json"
    if prepared["bound_files_sha256"].get(str(dataset_path.relative_to(ROOT))) != file_sha256(dataset_path):
        raise ValueError("evidence_review_gold_binding_changed")
    gold = {row["task_id"]: row for row in read_json(dataset_path)["items"]}
    run_sha = file_sha256(run / "protocol.json")
    tasks, mapping = [], []
    for task_id in TASK_IDS:
        reference = gold[task_id]
        required = [
            fact["fact_id"] + "：" + json.dumps({name: value for name, value in fact.items() if name != "support"}, ensure_ascii=False)
            for fact in reference["facts"]
        ]
        required += [json.dumps(value, ensure_ascii=False) for value in reference.get("required_relations", [])]
        if not required:
            required = ["识别证据不足，说明题目所需字段/数据缺口，不编造无法求得的精确结果"]
        task = {
            "task_id": task_id, "question": reference["turns"][0],
            "reference": {name: reference.get(name) for name in ("answerable", "facts", "required_relations", "missing_requirements")},
            "required_items": required, "answers": [],
        }
        arms = list(arm_order)
        if int(hashlib.sha256((run_sha + task_id).encode()).hexdigest(), 16) % 2:
            arms.reverse()
        for label, arm in zip(("A", "B"), arms):
            record = next(row for row in records if row["task_id"] == task_id and row["arm"] == arm)
            capture = run / arm / "capture"
            inputs = [
                read_json(path) for path in sorted(capture.glob("*_input.json"))
                if read_json(path).get("trace_id") == record["trace_id"]
            ]
            inputs.sort(key=lambda row: row["recorded_at"])
            materials = []
            for item in inputs:
                if item["stage"] == "rag_generation":
                    contexts = item.get("kwargs", {}).get("contexts", [])
                    for text in contexts:
                        materials.append({"material_id": len(materials) + 1, "text": text, "relevance": None})
            provider_messages = []
            for path in sorted((capture / "provider_requests").glob("*.json")):
                request = read_json(path)
                if request.get("trace_id") == record["trace_id"]:
                    payload = request.get("request_json", {})
                    if payload.get("messages"):
                        provider_messages.append({"model": payload.get("model"), "messages": payload["messages"]})
            response = record.get("response", {})
            task["answers"].append({
                "label": label, "answer": response.get("content", ""),
                "http_status": record.get("http_status"), "error_type": record.get("error_type"),
                "references": response.get("references", []), "materials": materials,
                "provider_messages": provider_messages,
                "required_items_status": [None] * len(required), "completion": None,
                "evidence_compliant": None, "unsupported_core_claim": None, "notes": "",
            })
            mapping.append({
                "task_id": task_id, "label": label, "arm": arm,
                "sequence": record["sequence"], "trace_id": record["trace_id"],
            })
        tasks.append(task)
    unbound = [
        read_json(path) for arm in arm_order
        for path in sorted((run / arm / "capture/provider_requests").glob("*.json"))
        if read_json(path).get("trace_id") is None
    ]
    data = {"version": "evidence_pair_human_review_v1", "run_sha256": run_sha,
            "experiment": "adaptive_evidence" if prepared.get("version") == "adaptive_evidence_pair_preparation_v1" else "evidence_repair",
            "provider_messages_scope": "exact_trace_only_other_originals_separate",
            "supplier_calls_without_trace": len(unbound),
            "reviewer": "", "reviewed_at": None, "tasks": tasks}
    output.mkdir(parents=True)
    write_json(output / "人工复核模板.json", data)
    write_json(output / "未关联供应商请求_原件集合.json", {
        "scope": "缺Trace调用不猜测逐题归属；原始HTTP正文完整保留，非新增调用",
        "calls": unbound,
    })
    write_json(output / "解盲映射_评分后查看.json", {"run_sha256": run_sha, "items": mapping})
    (output / "集中人工复核.html").write_text(render_review_html(review_template(data), data), encoding="utf-8")
    return {"tasks": 6, "answers": 12, "review_pending": True,
            "generation_materials": sum(len(answer["materials"]) for task in tasks for answer in task["answers"])}


def technical_summary(run: Path) -> dict[str, Any]:
    """汇总真实供应商usage和延迟；缺失不补零，估算费用不等于账单。"""
    budget = read_json(run / "budget.json")
    records = [read_json(path) for path in sorted((run / "turns").glob("*.json"))]
    arms = {}
    protocol = read_json(run / "protocol.json") if (run / "protocol.json").exists() else {}
    for arm in protocol.get("arm_order", ARMS):
        calls = [read_json(path) for path in (run / arm / "capture/provider_usage").glob("*.json")]
        cost, input_tokens, output_tokens, missing = 0.0, 0, 0, 0
        models = Counter()
        for call in calls:
            models[call["model"]] += 1
            usage = call.get("usage")
            if not isinstance(usage, dict):
                missing += 1
                continue
            consumed = usage.get("input_tokens", usage.get("prompt_tokens", usage.get("total_tokens")))
            produced = usage.get("output_tokens", usage.get("completion_tokens", 0))
            if consumed is None:
                missing += 1
                continue
            rates = budget["prices_per_million"][call["model"]]
            input_tokens += consumed
            output_tokens += produced
            cost += (consumed * rates["input"] + produced * rates["output"]) / 1_000_000
        selected = [row for row in records if row["arm"] == arm]
        arms[arm] = {
            "supplier_attempts": len(calls), "models": dict(models),
            "usage_missing_calls": missing, "reported_input_tokens": input_tokens,
            "reported_output_tokens": output_tokens, "reported_usage_list_price_estimate_cny": cost,
            "http_latency_median_seconds": median(row["elapsed_seconds"] for row in selected) if selected else None,
            "references_returned": sum(len(row.get("response", {}).get("references", [])) for row in selected),
            "supplier_http_status_counts": dict(Counter(str(call.get("http_status")) for call in calls)),
        }
    return {"per_arm": arms, "billing_scope": "仅已报告usage按批准保守目录价估计，非实际账单；缺失另列",
            "business_success_pending_human": True}


def review_template(data: dict[str, Any]) -> str:
    """新实验使用独立标题和导出名称，原实验展示保持原样。"""
    return REVIEW_HTML.replace("引用修复六题", "按需证据六题") if data.get("experiment") == "adaptive_evidence" else REVIEW_HTML


def cmd_evidence_comparison_review(args: argparse.Namespace) -> int:
    """真实采集后离线生成唯一集中入口，不调用模型。"""
    run = Path(args.run_dir).resolve()
    result = prepare_review(run, Path(args.prepared_dir).resolve(), Path(args.out_dir).resolve())
    write_json(run / "技术采集汇总.json", technical_summary(run))
    print(json.dumps(result, ensure_ascii=False))
    return 0


def refresh_review(directory: Path) -> dict[str, Any]:
    """只刷新既有复核HTML，留存旧展示和校验清单，不写模板及执行原件。"""
    directory = directory.resolve()
    template = directory / "人工复核模板.json"
    html = directory / "集中人工复核.html"
    original_sha = file_sha256(template)
    data = read_json(template)
    rendered = render_review_html(review_template(data), data)
    history = directory / "展示历史" / file_sha256(html)[:16]
    history.mkdir(parents=True, exist_ok=True)
    for name in ("集中人工复核.html", "manifest.json", "展示整理记录.json"):
        source = directory / name
        if source.exists():
            target = history / name
            if target.exists() and file_sha256(target) != file_sha256(source):
                raise ValueError("evidence_review_history_collision")
            if not target.exists():
                shutil.copy2(source, target)
    temporary = directory / "集中人工复核.html.tmp"
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(html)
    if file_sha256(template) != original_sha:
        raise ValueError("evidence_review_template_changed")
    warnings = [task_id for task_id, view in build_presentation(data)["tasks"].items() if view["encoding_warning"]]
    result = {
        "presentation_version": "readable_review_v1", "run_sha256": data["run_sha256"],
        "template_sha256_unchanged": original_sha, "html_sha256": file_sha256(html),
        "previous_presentation": str(history.relative_to(directory)),
        "encoding_warning_tasks": warnings, "model_calls": 0,
        "raw_answers_and_scores_unchanged": True,
        "implementation_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("evidence_review.py", "evidence_review_view.py")
        },
    }
    (directory / "展示整理记录.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = [
        {"file": path.name, "sha256": file_sha256(path)}
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name != "manifest.json"
    ]
    (directory / "manifest.json").write_text(json.dumps({"files": files}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def cmd_evidence_comparison_review_refresh(args: argparse.Namespace) -> int:
    """通过统一评测入口执行离线展示整理。"""
    print(json.dumps(refresh_review(Path(args.review_dir)), ensure_ascii=False))
    return 0
