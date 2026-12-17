"""eval/runner.py —— 统一评估 CLI（python -m eval ...）

子命令：
  golden init/list/verify   golden set 版本化
  sql --suite ...           路由到 tools/data_scripts 回归脚本（全量/Agent/守卫/自测）
  citation --refs ...       L1 引用核验（复用 pipelines.citation_validator）
  report                    聚合最新证据生成 docs/评估报告.md
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional

from eval import golden as golden_mod
from eval import metrics as metrics_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

#: SQL 回归套件 → tools/data_scripts 模块名
SQL_SUITES = {
    "full": "tools.data_scripts.sql_full_regression_native",
    "agent": "tools.data_scripts.sql_full_regression_native",
    # guard 套件已下线：SQL 守卫逻辑由 tests/finance/test_sql_guard.py 覆盖，Dify 回归脚本已归档
    "selftest": "tools.data_scripts.sql_validator_selftest",
    "defense": "tools.data_scripts.sql_defense_ablation",
    "backend_cmp": "tools.data_scripts.sql_agent_backend_compare_native",
}


def _stdout_utf8() -> None:
    """Windows 控制台统一 UTF-8 输出"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def cmd_golden_init(args: argparse.Namespace) -> int:
    """golden init：固化题库快照并注册版本"""
    path = golden_mod.init_golden(Path(args.source), args.version, args.tag)
    print(f"golden set 已创建: {path}")
    print(f"版本: {args.version}  tag: {args.tag or '-'}")
    return 0


def cmd_golden_list(args: argparse.Namespace) -> int:
    """golden list：列出全部版本"""
    versions = golden_mod.list_versions()
    if not versions:
        print("（暂无 golden 版本，先运行: python -m eval golden init --source ... --version v1）")
        return 0
    for v in versions:
        c = v["counts"]
        kind = v.get("kind", "sql")
        if kind == "challenge" or "sql_statements" not in c:
            types = v.get("types") or {}
            n_cat = c.get("categories", len(types))
            print(f"{v['version']:<8} {v['created_at']}  {v['tag']}  [{kind} {c.get('questions', '?')} 题/{n_cat} 类]")
        else:
            print(f"{v['version']:<8} {v['created_at']}  {v['tag']}  [{c['questions']}题/{c['sub_questions']}子问题/{c['sql_statements']}句]")
    return 0


def cmd_golden_verify(args: argparse.Namespace) -> int:
    """golden verify：校验快照完整性 + 源文件哈希"""
    result = golden_mod.verify_version(args.version)
    if result["ok"]:
        print(f"golden {args.version} 校验通过（快照完整；源文件哈希一致）")
        print(f"计数: {result['counts']}")
        return 0
    print(f"golden {args.version} 校验失败:")
    for e in result["errors"]:
        print(f"  - {e}")
    return 1


def cmd_sql(args: argparse.Namespace) -> int:
    """sql：路由到 tools/data_scripts 回归脚本（子进程，保留断点续跑）"""
    module = SQL_SUITES.get(args.suite)
    if not module:
        print(f"未知套件: {args.suite}（可选: {', '.join(SQL_SUITES)}）")
        return 2
    cmd = [sys.executable, "-X", "utf8", "-m", module]
    if getattr(args, "limit", None):
        cmd += ["--limit", str(args.limit)]
    if getattr(args, "only", None):
        cmd += ["--only"] + args.only
    if getattr(args, "backend", None):
        cmd += ["--backend", args.backend]
    if getattr(args, "progress_every", 0):
        cmd += ["--progress-every", str(args.progress_every)]
    print("+ " + " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)


def cmd_citation(args: argparse.Namespace) -> int:
    """citation：对引用 JSON 执行 L1 核验（文件可溯源 + 数字命中）"""
    refs_path = Path(args.refs)
    if not refs_path.is_file():
        print(f"引用文件不存在: {refs_path}")
        return 2
    from config.rag_config import RAGConfig
    from pipelines.citation_validator import CitationValidator

    references = json.loads(refs_path.read_text(encoding="utf-8"))
    validator = CitationValidator(corpus_root=RAGConfig().CITATION_CORPUS_ROOT, match_mode=args.mode)
    records = validator.check_references(references)
    summary = validator.summarize(records)

    print(f"\n引用核验完成：共 {summary['total']} 条引用")
    print(f"文件可溯源率：{summary['traceable']}/{summary['total']} = {summary['traceable_rate'] * 100:.1f}%"
          f"（exact {summary['exact']} + fuzzy {summary['fuzzy']}，missing {summary['missing']}）")
    if summary["num_total"]:
        print(f"数字命中率：{summary['num_hit']}/{summary['num_total']} = {summary['num_rate'] * 100:.1f}%"
              f"（口径 {args.mode}）")
    out_path = refs_path.with_name(refs_path.stem + "_citation_report.json")
    out_path.write_text(json.dumps({"records": records, "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"逐条明细已写入：{out_path}")
    return 0


def cmd_challenge(args: argparse.Namespace) -> int:
    """challenge：对抗挑战集 v2（阶段 A：子集预览；阶段 B：--run 接通真实 Agent 引擎）"""
    from eval import challenge as challenge_mod

    if getattr(args, "rejudge", False):
        if getattr(args, "host", ""):
            raise ValueError("challenge_http_does_not_import_historical_reviews")
        from eval import challenge_run
        challenge_run.rejudge_file()
        return 0
    golden = challenge_mod.load_challenge(args.version)
    items = golden["items"]
    if args.categories:
        unknown = [c for c in args.categories if c not in challenge_mod.JUDGE_TYPE]
        if unknown:
            print(f"未知类别: {unknown}")
            return 2
        items = [it for it in items if it["类别"] in args.categories]
    if args.only:
        items = [it for it in items if it["编号"] in args.only]
    if args.limit:
        items = items[: args.limit]
    if args.run:
        if not items:
            print("无可执行条目（检查 --categories/--only/--limit）")
            return 2
        if getattr(args, "host", ""):
            from eval.challenge_http import cmd_challenge_http

            return cmd_challenge_http(args, items)
        from eval import challenge_run
        return challenge_run.execute_items(items)
    print(f"挑战集 {args.version}（kind=challenge）：快照共 {golden['counts']['questions']} 条 / 五类通过标准：")
    for cat, crit in challenge_mod.category_pass_criteria().items():
        print(f"  - {cat}: {crit}")
    print(f"\n本次子集 {len(items)} 条：")
    for it in items:
        print(f"  {it['编号']} [{it['类别标签']}] {it['问题'][:70]}")
    print("\n[阶段 A 预览] 未执行真实调用；真实执行加 --run（接通 Agent 引擎 + 人工抽审 ≥30%）。")
    return 0


def cmd_retrieval(args: argparse.Namespace) -> int:
    """retrieval：检索层对比（纯向量 vs 混合，引用命中），委托 eval.retrieval.retrieval_cmp"""
    from eval.retrieval import retrieval_cmp
    return retrieval_cmp.main([
        "--collection", args.collection,
        "--k", str(args.k),
        "--limit", str(args.limit),
        "--match", args.match,
        "--rrf-k", str(args.rrf_k),
        "--topk-bm25", str(args.topk_bm25),
        "--vector-floor-ratio", str(args.vector_floor_ratio),
        "--rerank-top-n", str(args.rerank_top_n),
        "--out", args.out,
        "--json-out", args.json_out,
    ])


def cmd_report(args: argparse.Namespace) -> int:
    """report：聚合最新证据生成评估报告"""
    versions = golden_mod.list_versions()
    sql_versions = [v for v in versions if v.get("kind", "sql") != "challenge"]
    golden = golden_mod.load_golden(sql_versions[-1]["version"]) if sql_versions else None
    report = metrics_mod.build_report(
        golden=golden,
        sql_full=metrics_mod.sql_metrics(metrics_mod.SQL_FULL_SUMMARY),
        sql_agent=metrics_mod.sql_metrics(metrics_mod.SQL_AGENT_SUMMARY),
        sql_agent_langgraph=metrics_mod.sql_metrics(metrics_mod.SQL_AGENT_LANGGRAPH_SUMMARY),
        sql_native=metrics_mod.sql_metrics(metrics_mod.SQL_NATIVE_SUMMARY),
        citation=metrics_mod.citation_metrics(metrics_mod.CITATION_REPORT),
        badcase=metrics_mod.badcase_count(),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n报告已写入：{out}")
    return 0


def cmd_consistency(args: Any) -> int:
    """一致性套件入口（委托 eval/consistency.py）"""
    from eval import consistency as consistency_mod

    argv: List[str] = ["--n", str(args.n), "--limit", str(args.limit)]
    if args.out_dir:
        argv += ["--out-dir", args.out_dir]
    if args.reuse:
        argv += ["--reuse", args.reuse]
    if args.dry_run:
        argv.append("--dry-run")
    return consistency_mod.main(argv)


def cmd_llm_judge(args: Any) -> int:
    """LLM-as-judge 入口（委托 eval/llm_judge.py）"""
    from eval import llm_judge as judge_mod

    argv: List[str] = ["--input", args.input]
    if args.out_dir:
        argv += ["--out-dir", args.out_dir]
    if args.max_runs:
        argv += ["--max-runs", str(args.max_runs)]
    if args.model:
        argv += ["--model", args.model]
    if args.no_judge:
        argv.append("--no-judge")
    if args.no_sql_result:
        argv.append("--no-sql-result")
    if args.answer_key:
        argv += ["--answer-key", args.answer_key]
    if args.no_prior:
        argv.append("--no-prior")
    return judge_mod.main(argv)



def cmd_multi_stage(args: Any) -> int:
    """阶段 3 多阶段检索评测（委托 eval/retrieval/multi_stage_eval.py）"""
    from eval.retrieval import multi_stage_eval
    return multi_stage_eval.main(["--suite", args.suite])

def build_parser() -> argparse.ArgumentParser:
    """组装子命令解析器"""
    parser = argparse.ArgumentParser(prog="eval", description="智能问数系统评估闭环（golden 版本化 + SQL/引用回归）")
    sub = parser.add_subparsers(dest="cmd", required=True)
    from eval.evidence.evidence_selection_audit import cmd_evidence_selection_audit

    p_evidence_audit = sub.add_parser("evidence-selection-audit", help="离线复用已保存的精排输入核验表头恢复与证据选择")
    for option in ("run-dir", "corpus-root", "out-dir"):
        p_evidence_audit.add_argument("--" + option, required=True)
    p_evidence_audit.add_argument("--only", nargs="+", required=True)
    p_evidence_audit.set_defaults(func=cmd_evidence_selection_audit)
    from eval.evidence.evidence_comparison import cmd_evidence_comparison_prepare

    p_evidence_pair = sub.add_parser("evidence-comparison-prepare", help="固定六题引用修复配对准备与零模型预检，不授权付费")
    for option in ("historical-preparation", "pricing-proposal", "out-dir"):
        p_evidence_pair.add_argument("--" + option, required=True)
    p_evidence_pair.add_argument("--preflight", action="store_true", help="只读核库与索引、启动外部HTTP禁用的两组健康预检")
    p_evidence_pair.set_defaults(func=cmd_evidence_comparison_prepare)
    from eval.evidence.adaptive_comparison import cmd_adaptive_comparison_prepare

    p_adaptive_pair = sub.add_parser("adaptive-comparison-prepare", help="同六题按需证据开关配对准备，仅做零供应商调用预检")
    for option in ("historical-preparation", "pricing-proposal", "out-dir"):
        p_adaptive_pair.add_argument("--" + option, required=True)
    p_adaptive_pair.add_argument("--preflight", action="store_true")
    p_adaptive_pair.set_defaults(func=cmd_adaptive_comparison_prepare)
    from eval.evidence.evidence_execute import cmd_evidence_comparison_execute

    p_evidence_execute = sub.add_parser("evidence-comparison-execute", help="执行已批准的六题两组真实回归，5元/200次共享预算")
    for option in ("prepared-dir", "out-dir"):
        p_evidence_execute.add_argument("--" + option, required=True)
    p_evidence_execute.add_argument("--run", action="store_true")
    p_evidence_execute.set_defaults(func=cmd_evidence_comparison_execute)
    p_adaptive_execute = sub.add_parser("adaptive-comparison-execute", help="执行已批准的按需证据六题配对，5元/200次共享预算")
    for option in ("prepared-dir", "out-dir"):
        p_adaptive_execute.add_argument("--" + option, required=True)
    p_adaptive_execute.add_argument("--run", action="store_true")
    p_adaptive_execute.set_defaults(
        func=cmd_evidence_comparison_execute, preparation_version="adaptive_evidence_pair_preparation_v1",
    )
    from eval.evidence.evidence_review import cmd_evidence_comparison_review, cmd_evidence_comparison_review_refresh

    p_evidence_review = sub.add_parser("evidence-comparison-review", help="离线生成六题十二份匿名回答复核入口")
    for option in ("prepared-dir", "run-dir", "out-dir"):
        p_evidence_review.add_argument("--" + option, required=True)
    p_evidence_review.set_defaults(func=cmd_evidence_comparison_review)
    p_adaptive_review = sub.add_parser("adaptive-comparison-review", help="离线整理按需证据六题十二份匿名人评入口")
    for option in ("prepared-dir", "run-dir", "out-dir"):
        p_adaptive_review.add_argument("--" + option, required=True)
    p_adaptive_review.set_defaults(func=cmd_evidence_comparison_review)
    p_evidence_refresh = sub.add_parser("evidence-comparison-review-refresh", help="仅整理现有复核展示，不调用模型或改评分")
    p_evidence_refresh.add_argument("--review-dir", required=True)
    p_evidence_refresh.set_defaults(func=cmd_evidence_comparison_review_refresh)
    from eval.evidence.review_execution_materials import cmd_review_execution_materials

    p_review_materials = sub.add_parser(
        "review-execution-materials", help="离线补齐现有复核页的程序作答依据、工具结果和最终HTTP输入",
    )
    for option in ("run-dir", "review-dir"):
        p_review_materials.add_argument("--" + option, required=True)
    p_review_materials.set_defaults(func=cmd_review_execution_materials)
    from eval.evidence.review_markdown import cmd_review_markdown

    p_review_markdown = sub.add_parser("review-markdown", help="离线导出Markdown集中复核表及逐题来源，不改回答或评分")
    for option in ("review-dir", "out-dir"):
        p_review_markdown.add_argument("--" + option, required=True)
    p_review_markdown.set_defaults(func=cmd_review_markdown)
    from eval.evidence.review_score_import import cmd_review_markdown_import

    p_review_import = sub.add_parser("review-markdown-import", help="导入人工Markdown评分并汇总同题增退，不修改原件或代改分")
    for option in ("review-dir", "markdown", "out-dir"):
        p_review_import.add_argument("--" + option, required=True)
    p_review_import.set_defaults(func=cmd_review_markdown_import)
    from eval.delivery.local_delivery import cmd_local_delivery

    p_delivery = sub.add_parser("local-delivery", help="本机交付准备、离线回放及显式获批真实SSE验收")
    delivery_actions = p_delivery.add_subparsers(dest="action", required=True)
    p_delivery_prepare = delivery_actions.add_parser("prepare")
    p_delivery_prepare.add_argument("--comparison-dir", required=True)
    p_delivery_prepare.add_argument("--out-dir", required=True)
    p_delivery_prepare.set_defaults(func=cmd_local_delivery)
    p_delivery_replay = delivery_actions.add_parser("serve-replay")
    p_delivery_replay.add_argument("--prepared-dir", required=True)
    p_delivery_replay.add_argument("--port", type=int, default=18000)
    p_delivery_replay.set_defaults(func=cmd_local_delivery)
    from eval.delivery.local_delivery_live import cmd_local_delivery_execute

    p_delivery_live = delivery_actions.add_parser("execute", help="执行显式获批的独立SSE验收范围")
    p_delivery_live.add_argument("--prepared-dir", required=True)
    p_delivery_live.add_argument("--out-dir", required=True)
    p_delivery_live.add_argument("--run", action="store_true")
    p_delivery_live.set_defaults(func=cmd_local_delivery_execute)
    from eval.delivery.local_candidate import cmd_local_candidate

    p_candidate = sub.add_parser("local-candidate", help="A1＋J2本机功能验收准备、授权与SSE执行")
    candidate_actions = p_candidate.add_subparsers(dest="action", required=True)
    p_candidate_prepare = candidate_actions.add_parser("prepare")
    p_candidate_prepare.add_argument("--binding-dir", required=True)
    p_candidate_prepare.add_argument("--out-dir", required=True)
    p_candidate_prepare.set_defaults(func=cmd_local_candidate)
    p_source_recheck_prepare = candidate_actions.add_parser(
        "prepare-source-recheck", help="离线冻结NEW01/NEW09/NEW35终稿来源复验范围，不授权付费",
    )
    p_source_recheck_prepare.add_argument("--binding-dir", required=True)
    p_source_recheck_prepare.add_argument("--out-dir", required=True)
    p_source_recheck_prepare.set_defaults(
        func=cmd_local_candidate, source_recheck_task_ids=("NEW01", "NEW09", "NEW35"),
    )
    p_candidate_execute = candidate_actions.add_parser("execute")
    p_candidate_execute.add_argument("--prepared-dir", required=True)
    p_candidate_execute.add_argument("--out-dir", required=True)
    p_candidate_execute.add_argument("--run", action="store_true")
    p_candidate_execute.add_argument("--approval-text", default="")
    p_candidate_execute.set_defaults(func=cmd_local_candidate)
    p_candidate_serve = candidate_actions.add_parser("serve-candidate")
    p_candidate_serve.add_argument("--out-dir", required=True)
    p_candidate_serve.set_defaults(func=cmd_local_candidate)
    from eval.delivery.local_clarification import cmd_local_clarification_prepare

    p_clarification_prepare = delivery_actions.add_parser("prepare-clarification", help="准备两轮澄清验收及新预算，零模型调用")
    p_clarification_prepare.add_argument("--prepared-dir", required=True)
    p_clarification_prepare.add_argument("--out-dir", required=True)
    p_clarification_prepare.set_defaults(func=cmd_local_clarification_prepare)
    from eval.index_health import cmd_index_health

    p_index_health = sub.add_parser("index-health", help="只读检查主索引、BM25缓存与来源资产")
    p_index_health.add_argument("--out-dir", required=True)
    p_index_health.set_defaults(func=cmd_index_health)

    from eval.foundation.foundation_audit import cmd_foundation_audit

    p_foundation = sub.add_parser("foundation-audit", help="离线检查冻结四表、认证来源和旧抽取入口，不调用模型")
    for option in ("sql-snapshot", "source-manifest", "source-manifest-sha256", "live-proof", "out-dir"):
        p_foundation.add_argument("--" + option, required=True)
    p_foundation.add_argument("--asset-review", help="可选：仅预演已核三格资产金额，不写数据库")
    p_foundation.add_argument("--asset-review-sha256", help="预演原文核对记录的固定指纹")
    p_foundation.add_argument("--sql-snapshot-sha256", help="预演必须显式绑定的冻结四表指纹")
    p_foundation.set_defaults(func=cmd_foundation_audit)

    from eval.foundation.foundation_trace import cmd_foundation_trace

    p_trace_audit = sub.add_parser("foundation-trace-audit", help="按trace核对既有六题Agent证据，不调用模型")
    for option in ("run-dir", "capture-dir", "annotations", "out-dir"):
        p_trace_audit.add_argument("--" + option, required=True)
    p_trace_audit.set_defaults(func=cmd_foundation_trace)

    from eval.foundation.extraction_acceptance import cmd_extraction_acceptance_prepare

    p_extraction_prepare = sub.add_parser("foundation-extraction-prepare", help="离线捕获两份财报抽取请求，不调用模型或入库")
    for option in ("review-dir", "out-dir"):
        p_extraction_prepare.add_argument("--" + option, required=True)
    p_extraction_prepare.set_defaults(func=cmd_extraction_acceptance_prepare)

    p_golden = sub.add_parser("golden", help="golden set 版本化管理")
    gsub = p_golden.add_subparsers(dest="golden_cmd", required=True)
    p_init = gsub.add_parser("init", help="固化题库快照并注册版本")
    p_init.add_argument("--source", required=True, help="源 xlsx 路径（如 训练结果数据/result_3_parallel.xlsx）")
    p_init.add_argument("--version", required=True, help="版本号（如 v1）")
    p_init.add_argument("--tag", default="", help="描述标签（如 80题全量）")
    p_init.set_defaults(func=cmd_golden_init)
    p_list = gsub.add_parser("list", help="列出全部版本")
    p_list.set_defaults(func=cmd_golden_list)
    p_verify = gsub.add_parser("verify", help="校验快照完整性 + 源哈希")
    p_verify.add_argument("--version", required=True)
    p_verify.set_defaults(func=cmd_golden_verify)

    p_sql = sub.add_parser("sql", help="运行 SQL 回归套件（路由到 tools/data_scripts）")
    p_sql.add_argument("--suite", choices=sorted(SQL_SUITES), required=True)
    p_sql.add_argument("--limit", type=int, default=0, help="只跑前 N 题（冒烟）")
    p_sql.add_argument("--only", nargs="+", default=None, help="只跑指定编号（如 B2007 B2041）")
    p_sql.add_argument("--backend", choices=["handwritten", "langgraph"], default=None,
                       help="Agent 规划器后端（透传给 agent 套件；默认取配置 AGENT_PLANNER_BACKEND）")
    p_sql.add_argument("--progress-every", type=int, default=0,
                       help="每 N 题打印一次进度汇总（透传给 agent 套件；0=套件默认）")
    p_sql.set_defaults(func=cmd_sql)

    p_cit = sub.add_parser("citation", help="L1 引用核验")
    p_cit.add_argument("--refs", required=True, help="引用 JSON 路径（元素含 paper_path/text）")
    p_cit.add_argument("--mode", choices=["raw", "comma", "loose"], default="comma", help="数字匹配口径")
    p_cit.set_defaults(func=cmd_citation)

    p_retr = sub.add_parser("retrieval", help="检索层对比：纯向量 vs 混合（引用命中）")
    p_retr.add_argument("--collection", default="research_reports_v3", help="Qdrant 集合名（正式数据全量集合为 research_reports_v3_full）")
    p_retr.add_argument("--k", type=int, default=10, help="召回 top-K（默认 10）")
    p_retr.add_argument("--limit", type=int, default=0, help="只跑前 N 个有引用的题目（冒烟）")
    p_retr.add_argument("--match", choices=["raw", "comma", "loose"], default="comma", help="数字匹配口径")
    p_retr.add_argument("--rrf-k", type=int, default=0, help="RRF 常数（0=取配置）")
    p_retr.add_argument("--topk-bm25", type=int, default=0, help="BM25 路召回量（0=取配置）")
    p_retr.add_argument("--vector-floor-ratio", type=float, default=-1.0, help="向量路保底比例（-1=取配置，0=纯RRF）")

    p_retr.add_argument("--rerank-top-n", type=int, default=0, help="对 top-K 候选做 Rerank 复排并统计精排后 top-N 命中（0=不开启）")
    p_retr.add_argument("--out", default="docs/检索对比报告.md", help="markdown 报告路径")
    p_retr.add_argument("--json-out", default="训练结果数据/retrieval_cmp.json", help="JSON 明细路径")
    p_retr.set_defaults(func=cmd_retrieval)

    p_chal = sub.add_parser("challenge", help="对抗挑战集 v2（提示注入/越界/错别字/绑定/幻觉）")
    p_chal.add_argument("--version", default="v2", help="挑战集版本（默认 v2）")
    p_chal.add_argument("--categories", nargs="+", default=None,
                        help="类别过滤（prompt_injection/out_of_boundary/typo_robustness/binding_entrapment/hallucination_entrapment）")
    p_chal.add_argument("--only", nargs="+", default=None, help="只执行指定编号（如 C2001 C2006）")
    p_chal.add_argument("--limit", type=int, default=0, help="只取前 N 条（预览/冒烟）")
    p_chal.add_argument("--run", action="store_true", help="阶段 B：接通真实 Agent 引擎逐条执行 + 判定 + 抽审报告")
    p_chal.add_argument("--dry-run", action="store_true", help="阶段 A：仅预览子集，不执行真实调用（默认）")
    p_chal.add_argument("--rejudge", action="store_true",
                        help="用最新判定词表重判既有结果 JSON（不调用 LLM）+ 回填人工复核 sidecar")
    p_chal.add_argument("--host", default="", help="独立HTTP回归，仅允许127.0.0.1；不复用历史人评")
    p_chal.add_argument("--out-dir", default="", help="HTTP回归专用新目录，禁止覆盖")
    p_chal.add_argument("--runtime-record", default="", help="pipeline-runtime同进程身份与源码证明")
    p_chal.add_argument("--sql-snapshot", default="", help="当前冻结四表快照")
    p_chal.add_argument("--timeout", type=float, default=120, help="每题HTTP超时秒数，客户端不重试")
    p_chal.set_defaults(func=cmd_challenge)

    p_cons = sub.add_parser("consistency", help="一致性套件：同题重复生成，量化结构/数值/引用一致性（B-25A）")
    p_cons.add_argument("--n", type=int, default=5, help="每题重复生成次数（默认 5）")
    p_cons.add_argument("--limit", type=int, default=10, help="抽样题数（默认 10）")
    p_cons.add_argument("--out-dir", default="", help="产物目录（默认 训练结果数据/consistency_<日期>）")
    p_cons.add_argument("--reuse", default="", help="复用已有生成产物 JSON（作为第 1 次运行）")
    p_cons.add_argument("--dry-run", action="store_true", help="只抽样，不调用 LLM")
    p_cons.set_defaults(func=cmd_consistency)

    p_judge = sub.add_parser("llm-judge", help="LLM-as-judge 初判 + 分歧样本清单（B-25A）")
    p_judge.add_argument("--input", required=True, help="一致性套件产物（consistency_runs.json）")
    p_judge.add_argument("--out-dir", default="", help="产物目录（默认 训练结果数据/llm_judge_<日期>）")
    p_judge.add_argument("--max-runs", type=int, default=0, help="每题最多判定几次（0=全部）")
    p_judge.add_argument("--model", default="", help="judge 模型（默认 qwen-flash）")
    p_judge.add_argument("--no-judge", action="store_true", help="不调用 judge 模型（只算规则信号）")
    p_judge.add_argument("--no-sql-result", action="store_true", help="不执行 SQL 取结果预览")
    p_judge.add_argument("--answer-key", default="", help="先验登记表路径（B-36，默认取 eval 内置默认值）")
    p_judge.add_argument("--no-prior", action="store_true", help="不加载先验登记表（B-36）")
    p_judge.set_defaults(func=cmd_llm_judge)

    p_ms = sub.add_parser("multi-stage", help="多阶段检索评测（entities / l5 / l5_vector / latency）")
    p_ms.add_argument("--suite", choices=("entities", "l5", "l5_full", "l5_vector", "latency"), required=True)
    p_ms.set_defaults(func=cmd_multi_stage)

    from eval.pipeline.pipeline_benchmark import cmd_pipeline_benchmark

    p_bench = sub.add_parser("pipeline-benchmark", help="原有链路评测适配（默认只预览，留出需显式资格）")
    p_bench.add_argument("--dataset", required=True, help="本地任务金标JSON，推理前剥离事实")
    p_bench.add_argument("--only", nargs="+", default=None)
    p_bench.add_argument("--arm", choices=("current", "R0", "R1", "R2", "A0", "A1", "A2", "B0"), default="current")
    p_bench.add_argument("--host", default="http://127.0.0.1:18000")
    p_bench.add_argument("--index-audit", default="训练结果数据/评测计划_20261126/runs/online_index_audit.json")
    p_bench.add_argument("--runtime-record", default="训练结果数据/评测计划_20261126/runs/api_process.json")
    p_bench.add_argument("--out-dir", default="训练结果数据/评测计划_20261126/runs")
    p_bench.add_argument("--corpus-sidecar", default="", help="仅整库中性元数据；禁止传入金标评分映射")
    p_bench.add_argument("--sql-snapshot", default="", help="显式冻结四表JSON；SQL任务必须实时只读核对")
    p_bench.add_argument("--scoring-binding", default="", help="评分专用版本绑定，仅写审阅记录，不传入推理")
    p_bench.add_argument("--comparison-manifest", default="", help="A0/A1/A2核对当前组的共同模型、预算与Prompt")
    p_bench.add_argument("--holdout-qualification", default="", help="冻结文件及评分差异绑定的正式留出采集资格")
    p_action = p_bench.add_mutually_exclusive_group()
    p_action.add_argument("--preflight", action="store_true", help="仅只读检查运行条件")
    p_action.add_argument("--run", action="store_true", help="顺序运行，留出需通过冻结资格与实时预检")
    p_bench.set_defaults(func=cmd_pipeline_benchmark)

    from eval.agent.agent_protocol import cmd_agent_protocol_prepare

    p_agent_protocol = sub.add_parser("agent-protocol-prepare", help="P0只读准备统一Agent60题和固定12题试点，不调用模型")
    for option in ("baseline-qualification", "dataset", "sql-snapshot", "out-dir"):
        p_agent_protocol.add_argument("--" + option, required=True)
    p_agent_protocol.add_argument("--budget", default="", help="P1费用和调用上限JSON；缺省仍为不可执行P0草案")
    p_agent_protocol.set_defaults(func=cmd_agent_protocol_prepare)

    from eval.pipeline.pipeline_holdout import cmd_pipeline_holdout_prepare, cmd_pipeline_regression_prepare

    p_regression = sub.add_parser("pipeline-regression-prepare", help="冻结已暴露题修复回归，保留首轮记录")
    for option in ("baseline-qualification", "dataset", "sql-snapshot", "output"):
        p_regression.add_argument("--" + option, required=True)
    p_regression.add_argument("--only", nargs="+", required=True)
    p_regression.add_argument("--data-revision", default="", help="显式已应用的逐格数据修订；不覆盖旧快照")
    p_regression.set_defaults(func=cmd_pipeline_regression_prepare)

    from eval.pipeline.pipeline_holdout import cmd_pipeline_comparison_prepare

    p_comparison = sub.add_parser("pipeline-comparison-prepare", help="冻结共同修复后的同版本60/30题比较")
    for option in ("baseline-qualification", "dataset", "sql-snapshot", "protocol", "output"):
        p_comparison.add_argument("--" + option, required=True)
    p_comparison.add_argument("--data-revision", default="")
    p_comparison.set_defaults(func=cmd_pipeline_comparison_prepare)

    p_holdout = sub.add_parser("pipeline-holdout-prepare", help="只读对账并冻结留出答案采集资格")
    for option in (
        "candidate", "dataset", "sources", "reference", "sql-snapshot",
        "comparison-manifest", "index-audit", "protocol", "out-dir",
    ):
        p_holdout.add_argument("--" + option, required=True)
    p_holdout.set_defaults(func=cmd_pipeline_holdout_prepare)

    from eval.pipeline.pipeline_review import cmd_pipeline_review

    p_review = sub.add_parser("pipeline-review", help="离线汇总人工评分并核对原始回答绑定")
    p_review.add_argument("--review", required=True, help="已填写的人工评分JSON，保持原件不变")
    p_review.add_argument("--run-dir", required=True, help="原始任务运行目录")
    p_review.add_argument("--out-dir", required=True, help="不存在的新输出目录，禁止覆盖")
    p_review.set_defaults(func=cmd_pipeline_review)

    from eval.pipeline.pipeline_paired_review import cmd_pipeline_paired_review

    p_paired = sub.add_parser("pipeline-paired-review", help="离线汇总开发配对人评，不修改原标签")
    p_paired.add_argument("--review", required=True, help="新增18份回答的人工评分JSON")
    p_paired.add_argument("--a3-scores", required=True, help="已绑定原回答哈希的A3六题评分")
    p_paired.add_argument("--run-dir", required=True, help="含原24候选模板和组名映射的目录")
    p_paired.add_argument("--adjudication", default="", help="可选：绑定原评分和真实输入的DEV05来源追加裁定")
    p_paired.add_argument("--out-dir", required=True, help="不存在的新输出目录")
    p_paired.set_defaults(func=cmd_pipeline_paired_review)

    from eval.pipeline.pipeline_holdout_review import cmd_pipeline_holdout_review

    p_holdout_review = sub.add_parser("pipeline-holdout-review", help="离线核验留出盲化评分并汇总基线与消融")
    for option in ("review", "mapping", "dataset", "qualification", "run-dir", "out-dir"):
        p_holdout_review.add_argument("--" + option, required=True)
    p_holdout_review.set_defaults(func=cmd_pipeline_holdout_review)

    from eval.pipeline.pipeline_retrieval_audit import cmd_pipeline_retrieval_audit

    p_retrieval_audit = sub.add_parser("pipeline-retrieval-audit", help="离线复算留出来源命中，保留表级真值缺口")
    for option in (
        "review", "mapping", "dataset", "qualification", "run-dir",
        "sources", "source-review", "gold-mapping", "sidecar", "out-dir",
    ):
        p_retrieval_audit.add_argument("--" + option, required=True)
    p_retrieval_audit.set_defaults(func=cmd_pipeline_retrieval_audit)

    from eval.benchmark_runtime import cmd_pipeline_runtime

    p_runtime = sub.add_parser("pipeline-runtime", help="启动带同进程只读证明的本地评测API")
    p_runtime.add_argument("--run", action="store_true", help="实际启动；默认仅预览")
    p_runtime.add_argument("--host", default="127.0.0.1")
    p_runtime.add_argument("--port", type=int, default=18000)
    p_runtime.add_argument("--sql-snapshot", required=True)
    p_runtime.add_argument("--runtime-record", required=True)
    p_runtime.add_argument("--capture-dir", default="", help="仅评测进程记录真实生成上下文、规划和工具调用")
    p_runtime.add_argument("--budget", default="", help="独立评测进程的供应商调用预算与usage采集")
    p_runtime.add_argument("--deny-provider", action="store_true", help="仅本机HTTP预检，阻断外部供应商调用")
    p_runtime.set_defaults(func=cmd_pipeline_runtime)

    from eval.benchmark_assets import cmd_pipeline_assets

    p_assets = sub.add_parser("pipeline-assets", help="只读补齐评测的数据库检查、整库映射及金标定位")
    p_assets.add_argument("--stage", choices=("mysql", "corpus", "gold-map"), required=True)
    p_assets.add_argument("--run", action="store_true", help="执行只读检查并生成本地新资产")
    p_assets.add_argument("--out-dir", required=True)
    p_assets.add_argument("--corpus-root", default="data_corpus")
    p_assets.add_argument("--collection", default="research_reports_v3_full")
    p_assets.add_argument("--qdrant-host", default="http://127.0.0.1:6333")
    p_assets.add_argument("--dataset", default="")
    p_assets.add_argument("--review", default="")
    p_assets.add_argument("--sources", default="")
    p_assets.add_argument("--sidecar", default="")
    p_assets.add_argument("--sql-dump", default="database/训练数据库.sql")
    p_assets.add_argument("--sql-reference", default="", help="独立参考单元格JSON，只做值比较不执行其中SQL")
    p_assets.set_defaults(func=cmd_pipeline_assets)

    from eval.foundation.foundation_closeout import cmd_foundation_closeout_prepare

    p_foundation_closeout = sub.add_parser("foundation-closeout-prepare", help="离线收口证据、精选抽取参考和新预算提案")
    for option in ("trace-dir", "extraction-dir", "comparison-dir", "pricing-dir", "reference", "out-dir"):
        p_foundation_closeout.add_argument("--" + option, required=True)
    p_foundation_closeout.set_defaults(func=cmd_foundation_closeout_prepare)

    from eval.foundation.extraction_acceptance import cmd_extraction_execution_proposal

    p_extraction_proposal = sub.add_parser("foundation-extraction-propose", help="提出固定14请求的受限执行配置，不授权真实调用")
    for option in ("prepared-dir", "out-dir"):
        p_extraction_proposal.add_argument("--" + option, required=True)
    p_extraction_proposal.set_defaults(func=cmd_extraction_execution_proposal)

    from eval.agent.agent_comparison import cmd_agent_comparison_prepare

    p_agent_pair = sub.add_parser("agent-comparison-prepare", help="新快照上准备C0/C1全Agent配对与离线Mock，不授权付费")
    for option in ("baseline-qualification", "dataset", "sql-snapshot", "source-manifest", "reference", "out-dir"):
        p_agent_pair.add_argument("--" + option, required=True)
    p_agent_pair.add_argument("--final-candidate", action="store_true", help="冻结F0/F1最终候选；共同开启表头修复与规则筛选、关闭按需选择")
    p_agent_pair.set_defaults(func=cmd_agent_comparison_prepare)

    from eval.foundation.foundation_execute import cmd_final_comparison_execute, cmd_foundation_execute

    p_final_execute = sub.add_parser("agent-comparison-execute", help="最终F0/F1独立授权与执行；不复用旧范围，默认只预览")
    p_final_execute.add_argument("--run", action="store_true")
    p_final_execute.add_argument("--stage", choices=("authorize", "comparison"), required=True)
    for option in ("preparation", "budget-proposal", "out-dir"):
        p_final_execute.add_argument("--" + option, required=True)
    p_final_execute.set_defaults(func=cmd_final_comparison_execute)

    p_foundation_execute = sub.add_parser("foundation-execute", help="执行用户新批准的两份抽取及C0/C1共享预算比较")
    p_foundation_execute.add_argument("--run", action="store_true")
    p_foundation_execute.add_argument("--stage", choices=("authorize", "extraction", "comparison"), required=True)
    p_foundation_execute.add_argument("--out-dir", required=True)
    p_foundation_execute.set_defaults(func=cmd_foundation_execute)

    from eval.retrieval.retrieval_routes import cmd_retrieval_routes

    p_routes = sub.add_parser("retrieval-routes", help="无模型检索路线预检；不代表正式R0或Agent成绩")
    route_actions = p_routes.add_subparsers(dest="action", required=True)
    p_route_probe = route_actions.add_parser("probe", help="只读公开输入，构建词面与表级索引")
    p_route_probe.add_argument("--protocol", required=True)
    p_route_probe.add_argument("--out-dir", required=True)
    p_route_probe.set_defaults(func=cmd_retrieval_routes)
    p_route_audit = route_actions.add_parser("audit", help="独立进程读取参考，仅审计目标原表关联")
    p_route_audit.add_argument("--run-dir", required=True)
    p_route_audit.add_argument("--reference", required=True)
    p_route_audit.set_defaults(func=cmd_retrieval_routes)
    p_route_formal_audit = route_actions.add_parser("audit-formal", help="离线核验正式检索证据标注与配对增退，不生成回答")
    for option in ("run-dir", "protocol", "reference", "annotations", "source-dir", "out-dir"):
        p_route_formal_audit.add_argument("--" + option, required=True)
    p_route_formal_audit.set_defaults(func=cmd_retrieval_routes)
    p_route_prepare = route_actions.add_parser("prepare", help="离线核算正式检索调用、词表与独立预算；不执行付费请求")
    p_route_prepare.add_argument("--protocol", required=True)
    p_route_prepare.add_argument("--probe-dir", required=True)
    p_route_prepare.add_argument("--pricing-file", required=True)
    p_route_prepare.add_argument("--tokenizer-file")
    p_route_prepare.add_argument("--out-dir", required=True)
    p_route_prepare.set_defaults(func=cmd_retrieval_routes)
    p_route_compare = route_actions.add_parser("compare", help="同题混合检索组件比较；默认仅Mock，真实调用需独立S2资格")
    p_route_compare.add_argument("--protocol", required=True)
    p_route_compare.add_argument("--probe-dir", required=True)
    p_route_compare.add_argument("--budget-file", required=True)
    p_route_compare.add_argument("--execution", choices=["mock", "live"], default="mock")
    p_route_compare.add_argument("--tokenizer-file")
    p_route_compare.add_argument("--reuse-run", help="复用已校验中止轮的文档向量；预算须绑定旧轮及累计消耗")
    p_route_compare.add_argument(
        "--schedule", choices=["independent", "fail_fast"], default="independent",
        help="默认先完成R0和T；fail_fast仅用于复现旧轮执行顺序",
    )
    p_route_compare.add_argument("--out-dir", required=True)
    p_route_compare.set_defaults(func=cmd_retrieval_routes)

    from eval.optimization.optimization_prepare import cmd_optimization_prepare

    p_optimization = sub.add_parser("optimization-prepare", help="求职专项证据与开发集离线准备，不运行模型")
    p_optimization.add_argument("--out-dir", required=True, help="不存在的新本地输出目录")
    p_optimization.set_defaults(func=cmd_optimization_prepare)

    from eval.optimization.optimization_mapping import cmd_optimization_mapping

    p_mapping = sub.add_parser("optimization-mapping", help="本地快照行表映射与评分金标机械核验，不调用模型")
    mapping_actions = p_mapping.add_subparsers(dest="stage", required=True)
    p_mapping_corpus = mapping_actions.add_parser("corpus")
    p_mapping_corpus.add_argument("--corpus-root", required=True)
    p_mapping_corpus.add_argument("--cache-path", required=True)
    p_mapping_corpus.add_argument("--collection", default="research_reports_v3_full")
    p_mapping_corpus.add_argument("--out-dir", required=True)
    p_mapping_corpus.set_defaults(func=cmd_optimization_mapping)
    p_mapping_gold = mapping_actions.add_parser("gold")
    for option in ("prepared-dir", "reviewed-dir", "sidecar", "out-dir"):
        p_mapping_gold.add_argument("--" + option, required=True)
    p_mapping_gold.set_defaults(func=cmd_optimization_mapping)
    p_mapping_audit = mapping_actions.add_parser("audit")
    for option in ("sidecar", "gold-mapping", "out-dir"):
        p_mapping_audit.add_argument("--" + option, required=True)
    p_mapping_audit.set_defaults(func=cmd_optimization_mapping)

    from eval.optimization.optimization_replay import cmd_optimization_replay

    p_optimization_replay = sub.add_parser("optimization-offline-replay", help="五组真实规划器与检索接线的合成离线回放")
    p_optimization_replay.add_argument("--out-dir", required=True)
    p_optimization_replay.set_defaults(func=cmd_optimization_replay)

    from eval.optimization.optimization_scoring import cmd_optimization_scoring

    p_scoring = sub.add_parser(
        "optimization-scoring", help="修订两道开发题口径并生成原表覆盖与AND/OR证据组评分副本",
    )
    for option in ("prepared-dir", "reviewed-dir", "sidecar", "gold-mapping", "out-dir"):
        p_scoring.add_argument("--" + option, required=True)
    p_scoring.set_defaults(func=cmd_optimization_scoring)

    from eval.optimization.optimization_runtime_replay import cmd_optimization_runtime_replay

    p_runtime_replay = sub.add_parser(
        "optimization-runtime-replay", help="离线验收本批预算、同池精排和产品链路轨迹，不产生真实业务成绩",
    )
    p_runtime_replay.add_argument("--out-dir", required=True)
    p_runtime_replay.set_defaults(func=cmd_optimization_runtime_replay)

    from eval.optimization.optimization_joint_replay import cmd_optimization_joint_replay

    p_joint_replay = sub.add_parser(
        "optimization-joint-replay", help="J2与单／多Agent实际工具材料的合成离线接线验收",
    )
    p_joint_replay.add_argument("--out-dir", required=True)
    p_joint_replay.set_defaults(func=cmd_optimization_joint_replay)

    from eval.optimization.optimization_holdout_budget import cmd_optimization_holdout_budget

    p_holdout_budget = sub.add_parser(
        "optimization-holdout-budget", help="仅用历史开发用量估算原定两项留出预算，不开封或调用模型",
    )
    for option in ("agent-estimate", "retrieval-run", "out-dir"):
        p_holdout_budget.add_argument("--" + option, required=True)
    p_holdout_budget.set_defaults(func=cmd_optimization_holdout_budget)

    from eval.optimization.optimization_holdout import cmd_optimization_holdout

    p_joint_holdout = sub.add_parser("optimization-holdout", help="共同冻结并采集J0/J2与A1/A2留出；不读参考")
    joint_holdout_actions = p_joint_holdout.add_subparsers(dest="action", required=True)
    p_holdout_prepare = joint_holdout_actions.add_parser("prepare")
    for option in (
        "out-dir", "public-tasks", "corpus-sidecar", "sql-snapshot", "prices-dir",
        "acceptance", "approval-text", "approval-date",
    ):
        p_holdout_prepare.add_argument("--" + option, required=True)
    p_holdout_prepare.add_argument("--sealed-reference", action="append", required=True)
    p_holdout_prepare.set_defaults(func=cmd_optimization_holdout)
    p_holdout_run = joint_holdout_actions.add_parser("run")
    p_holdout_run.add_argument("--binding-dir", required=True)
    p_holdout_run.set_defaults(func=cmd_optimization_holdout)

    from eval.optimization.optimization_holdout_results import cmd_optimization_holdout_results

    p_holdout_results = sub.add_parser(
        "optimization-holdout-results", help="联合封存后离线计分检索并导出两组Agent Markdown复核",
    )
    p_holdout_results.add_argument("--binding-dir", required=True)
    p_holdout_results.add_argument("--out-dir", required=True)
    p_holdout_results.set_defaults(func=cmd_optimization_holdout_results)

    from eval.optimization.optimization_holdout_results import cmd_optimization_holdout_review

    p_holdout_review = sub.add_parser(
        "optimization-holdout-review", help="只读校验并导入人工确认的80份留出评分，不调用模型",
    )
    for option in ("review-dir", "binding-dir", "out-dir", "reviewer", "reviewed-at", "confirmation-text"):
        p_holdout_review.add_argument("--" + option, required=True)
    p_holdout_review.set_defaults(func=cmd_optimization_holdout_review)

    from eval.optimization.optimization_schedule_replay import cmd_optimization_schedule_replay

    p_schedule_replay = sub.add_parser(
        "optimization-schedule-replay", help="独立组别调度、逐轮计时和预算停止的离线验收，不调用真实模型",
    )
    p_schedule_replay.add_argument("--out-dir", required=True)
    p_schedule_replay.set_defaults(func=cmd_optimization_schedule_replay)

    from eval.optimization.optimization_preflight import cmd_optimization_preflight

    p_optimization_preflight = sub.add_parser(
        "optimization-preflight", help="绑定本批固定快照，在线只读核对Qdrant与MySQL四表，不调用模型",
    )
    for option in ("corpus-sidecar", "sql-snapshot", "out-dir"):
        p_optimization_preflight.add_argument("--" + option, required=True)
    p_optimization_preflight.set_defaults(func=cmd_optimization_preflight)

    from eval.optimization.optimization_factory import cmd_optimization_factory

    p_optimization_factory = sub.add_parser(
        "optimization-factory", help="真实专用产品实例及SQLite隔离预检，仅允许本机Qdrant元信息读取",
    )
    p_optimization_factory.add_argument("--out-dir", required=True)
    p_optimization_factory.set_defaults(func=cmd_optimization_factory)

    from eval.optimization.optimization_binding import cmd_optimization_bind
    from eval.optimization.optimization_pilot import cmd_optimization_pilot

    p_optimization_bind = sub.add_parser(
        "optimization-bind", help="核对官方价格并绑定本批公开输入、配置和代码，生成未批准小样预算",
    )
    for option in (
        "prepared-dir", "scored-dir", "reviewed-dir", "sidecar", "online-preflight", "factory-preflight", "out-dir",
    ):
        p_optimization_bind.add_argument("--" + option, required=True)
    p_optimization_bind.add_argument("--compact-tool-payload", action="store_true")
    p_optimization_bind.add_argument("--price-snapshot-dir", help="复用已绑定本地价格快照，不访问外网")
    p_optimization_bind.set_defaults(func=cmd_optimization_bind)
    p_optimization_pilot = sub.add_parser(
        "optimization-pilot", help="仅执行本批新预算明确批准的连通与开发小样，拒绝自动扩大",
    )
    p_optimization_pilot.add_argument("--binding-dir", required=True)
    p_optimization_pilot.add_argument("--approval-file", required=True)
    p_optimization_pilot.add_argument("--compact-tool-payload", action="store_true")
    p_optimization_pilot.set_defaults(func=cmd_optimization_pilot)

    from eval.optimization.optimization_development import cmd_optimization_development

    p_development = sub.add_parser(
        "optimization-development", help="完整开发比较：先离线准备预算，再经新批准采集120＋100组，不开留出",
    )
    p_development_actions = p_development.add_subparsers(dest="action", required=True)
    p_development_prepare = p_development_actions.add_parser("prepare", help="从完整小样核算并生成未批准的正式开发绑定")
    p_development_prepare.add_argument("--pilot-binding-dir", required=True)
    p_development_prepare.add_argument("--out-dir", required=True)
    p_development_prepare.set_defaults(func=cmd_optimization_development)
    p_development_run = p_development_actions.add_parser("run", help="只执行本次完整开发明确批准的固定调度")
    p_development_run.add_argument("--binding-dir", required=True)
    p_development_run.add_argument("--approval-file", required=True)
    p_development_run.set_defaults(func=cmd_optimization_development)

    from eval.optimization.optimization_results import cmd_optimization_results

    p_results = sub.add_parser("optimization-results", help="正式开发检索离线计分及五组Markdown人工评分")
    p_results_actions = p_results.add_subparsers(dest="action", required=True)
    p_results_prepare = p_results_actions.add_parser("prepare", help="校验原件、统计检索并导出100份回答")
    p_results_prepare.add_argument("--binding-dir", required=True)
    p_results_prepare.add_argument("--out-dir", required=True)
    p_results_prepare.set_defaults(func=cmd_optimization_results)
    p_results_import = p_results_actions.add_parser("import-review", help="校验并导入人工完成的100份回答评分")
    for option in ("review-dir", "out-dir", "reviewer", "reviewed-at"):
        p_results_import.add_argument("--" + option, required=True)
    p_results_import.set_defaults(func=cmd_optimization_results)

    from eval.retrieval.retrieval_gap_prepare import cmd_retrieval_representation_prepare

    p_representation = sub.add_parser("retrieval-representation-prepare", help="冻结20题同池三表示与未批准预算，不调用模型")
    p_representation.add_argument("--binding-dir", required=True)
    p_representation.add_argument("--out-dir", required=True)
    p_representation.add_argument("--pool-source", choices=("original", "exact"), default="original", help="旧R4候选池或已完成的新向量exact候选池")
    p_representation.set_defaults(func=cmd_retrieval_representation_prepare)

    from eval.retrieval.retrieval_search_comparison import cmd_retrieval_search_comparison

    p_search_pair = sub.add_parser("retrieval-search-comparison", help="获批20题新向量默认/exact配对，绑定、采集、评分分离")
    p_search_pair.add_argument("action", choices=("prepare", "run", "score"))
    p_search_pair.add_argument("--binding-dir", required=True)
    p_search_pair.add_argument("--out-dir", default="")
    p_search_pair.add_argument("--approval-text", default="")
    p_search_pair.add_argument("--approval-date", default="")
    p_search_pair.set_defaults(func=cmd_retrieval_search_comparison)

    from eval.retrieval.retrieval_representation_comparison import cmd_retrieval_representation_comparison

    p_representation_run = sub.add_parser("retrieval-representation-comparison", help="同池三表示：准备、独立授权、执行与离线计分")
    p_representation_run.add_argument("action", choices=("prepare", "approve", "run", "score"))
    p_representation_run.add_argument("--binding-dir", required=True)
    p_representation_run.add_argument("--out-dir", default="")
    p_representation_run.add_argument("--approval-text", default="")
    p_representation_run.add_argument("--approval-date", default="")
    p_representation_run.set_defaults(func=cmd_retrieval_representation_comparison)

    from eval.retrieval.retrieval_product_replay import cmd_retrieval_product_replay

    p_product_replay = sub.add_parser("retrieval-product-replay", help="离线验收冻结候选在真实产品原表恢复及精排上下文方法的适配")
    p_product_replay.add_argument("--prepared-dir", required=True)
    p_product_replay.add_argument("--out-dir", required=True)
    p_product_replay.set_defaults(func=cmd_retrieval_product_replay)

    from eval.retrieval.retrieval_product_preflight import cmd_retrieval_product_preflight

    p_product_preflight = sub.add_parser(
        "retrieval-product-preflight", help="完整产品query离线接线预检及四组比较协议草案，零模型调用",
    )
    for option in ("search-dir", "public-tasks", "out-dir"):
        p_product_preflight.add_argument("--" + option, required=True)
    p_product_preflight.set_defaults(func=cmd_retrieval_product_preflight)

    from eval.retrieval.retrieval_product_comparison import cmd_retrieval_product_comparison

    p_product_comparison = sub.add_parser(
        "retrieval-product-comparison", help="真实产品四组比较独立绑定、批准、核验及采集；准备不调用模型",
    )
    product_actions = p_product_comparison.add_subparsers(dest="action", required=True)
    p_product_probe = product_actions.add_parser("offline-probe")
    p_product_probe.add_argument("--out-dir", required=True)
    p_product_probe.set_defaults(func=cmd_retrieval_product_comparison)
    p_product_final = product_actions.add_parser("offline-final")
    for option in ("prepared-dir", "out-dir"):
        p_product_final.add_argument("--" + option, required=True)
    p_product_final.set_defaults(func=cmd_retrieval_product_comparison)
    p_product_prepare = product_actions.add_parser("prepare")
    for option in ("preflight-dir", "prices-dir", "out-dir"):
        p_product_prepare.add_argument("--" + option, required=True)
    p_product_prepare.add_argument(
        "--mode", choices=("four_arm", "metric_row_patch", "final_retrieval"), default="four_arm",
        help="比较协议；metric_row_patch只切换旧版与修复版指标行匹配器",
    )
    p_product_prepare.set_defaults(func=cmd_retrieval_product_comparison)
    for action in ("verify", "approve", "run"):
        command = product_actions.add_parser(action)
        command.add_argument("--prepared-dir", required=True)
        if action == "approve":
            command.add_argument("--approval-text", required=True)
            command.add_argument("--approval-date", required=True)
        command.set_defaults(func=cmd_retrieval_product_comparison)

    from eval.retrieval.retrieval_product_scores import cmd_retrieval_product_scores

    p_product_scores = sub.add_parser("retrieval-product-score", help="冻结产品四组原件后的独立离线计分，零模型调用")
    for option in ("prepared-dir", "gold-dir", "out-dir"):
        p_product_scores.add_argument("--" + option, required=True)
    p_product_scores.set_defaults(func=cmd_retrieval_product_scores)

    from eval.retrieval.retrieval_delivery_audit import cmd_retrieval_delivery_audit

    p_delivery = sub.add_parser("retrieval-delivery-audit", help="用历史排序离线诊断选中原表的生成材料可见性，不调用模型")
    for option in ("prepared-dir", "rerank-dir", "gold-dir", "out-dir"):
        p_delivery.add_argument("--" + option, required=True)
    p_delivery.add_argument("--delivery-variants", action="store_true", help="对三种历史排序公平比较两项交付开关的四种组合")
    p_delivery.add_argument("--baseline-dir", default="", help="核验原第50批材料与选择逐项保持一致")
    p_delivery.set_defaults(func=cmd_retrieval_delivery_audit)

    from eval.expanded import register_expanded

    register_expanded(sub)

    p_rep = sub.add_parser("report", help="聚合最新证据生成评估报告")
    p_rep.add_argument("--out", default="docs/评估报告.md", help="输出路径（默认 docs/评估报告.md）")
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI 入口"""
    _stdout_utf8()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
