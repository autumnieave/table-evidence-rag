"""扩展题集：隔离输入与参考，固定候选位置、同题对照和本地结果目录。"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from eval.benchmark_assets import dump_json, file_sha256

ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(rows: list[dict]) -> dict[str, dict]:
    indexed = {row["task_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate_task_id")
    return indexed


def load_set(data: Path) -> tuple[dict, dict, dict, dict]:
    """核对清单哈希、逐轮问题和共享编号，返回 Agent、RAG、私有参考与检索目标。"""
    manifest = _read(data / "manifest.json")
    names = ("agent_questions.json", "rag_questions.json", "private_reference.json", "retrieval_reference.json")
    for name in names:
        if file_sha256(data / name) != manifest["sha256"][name]:
            raise ValueError(f"dataset_hash_mismatch: {name}")
    agent, rag, refs = [_index(_read(data / name)["items"]) for name in names[:3]]
    targets = _read(data / names[3])["gold_tables"]
    if (len(agent) != manifest["tasks"] or agent.keys() != refs.keys()
            or rag.keys() != targets.keys() or not rag.keys() <= agent.keys()
            or sum(len(x["turns"]) for x in agent.values()) != manifest["turns"]):
        raise ValueError("dataset_views_mismatch")
    for key, ref in refs.items():
        if not ref["turns"] or ref["turns"] != agent[key]["turns"]:
            raise ValueError("agent_turns_mismatch")
        if key in rag and (ref["turns"] != rag[key]["turns"] or len(ref["turns"]) != 1
                           or not targets[key] or targets[key] != ref["required_tables"]):
            raise ValueError("rag_target_mismatch")
    return agent, rag, refs, targets


def retrieval_scores(ranks: dict[str, list], targets: dict[str, list]) -> dict:
    """以原始前十候选的位置计分；重复表、未映射点和正文都占名次。"""
    if not targets or ranks.keys() != targets.keys():
        raise ValueError("incomplete_rankings")
    first, complete, cross = [], [], []
    for key, gold in targets.items():
        top = ranks[key][:10]
        first.append(next((1 / i for i, x in enumerate(top, 1) if x in gold), 0))
        complete.append(set(gold) <= set(top))
        if len(set(gold)) > 1:
            cross.append(complete[-1])
    n = len(first)
    return {"n": n, "hit_count": sum(bool(x) for x in first), "hit@10": sum(bool(x) for x in first) / n,
            "mrr@10": sum(first) / n, "all_count": sum(complete), "all@10": sum(complete) / n,
            "cross_all_count": sum(cross), "cross_n": len(cross)}


def _reference_sql(config: Any, refs: dict) -> dict:
    import pymysql

    if config.MYSQL_HOST not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("local_mysql_required")
    rows = {}
    with pymysql.connect(host=config.MYSQL_HOST, port=int(config.MYSQL_PORT), user=config.MYSQL_USER,
                         password=config.MYSQL_PASSWORD, database=config.MYSQL_DATABASE, charset="utf8mb4") as conn:
        with conn.cursor() as cur:
            cur.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
            for key, ref in refs.items():
                if ref["category_code"] == "sql":
                    cur.execute("SELECT stock_abbr, net_profit FROM income_sheet WHERE stock_code=%s "
                                "AND report_year=%s AND report_period=%s", tuple(ref["params"]))
                    result = cur.fetchall()
                    rows[key] = (len(result) == 1 and result[0][0] in ref["turns"][0]
                                 and Decimal(str(result[0][1])) == Decimal(ref["source_record"]["value"]))
        conn.rollback()
    return rows


def _points(sidecar: Path) -> tuple[dict, dict]:
    binding = _read(sidecar / "manifest.json")
    path = sidecar / "points.jsonl"
    if file_sha256(path) != binding["files_sha256"][path.name]:
        raise ValueError("mapping_changed")
    with path.open(encoding="utf-8") as stream:
        points = {str(row["id"]): row for row in map(json.loads, stream)}
    if len(points) != binding["counts"]["points"]:
        raise ValueError("incomplete_mapping")
    return binding, points


def _baseline(config: Any, args: argparse.Namespace, rag: dict, refs: dict, targets: dict) -> dict:
    binding, points = _points(args.sidecar)
    cache = Path(binding["cache_path"]).resolve()
    if cache.parent != ROOT / "database" or file_sha256(cache) != binding["cache_sha256"]:
        raise ValueError("unexpected_local_cache")
    sql = _reference_sql(config, refs)
    dump_json(args.output / "reference_sql.json", sql)
    with cache.open("rb") as stream:
        bm25 = pickle.load(stream)
    ranks = {}
    for key, row in rag.items():
        hits = bm25.retrieve(row["turns"][0], top_k=10)
        ranks[key] = [points[str(hit["id"])]["table_id"] for hit in hits]
    dump_json(args.output / "bm25.json", ranks)
    return {"reference_sql": {"matched": sum(sql.values()), "n": len(sql)},
            "bm25": retrieval_scores(ranks, targets), "cache_sha256": binding["cache_sha256"]}


def build_pairs(agent: dict, refs: dict, count: int) -> tuple[dict, dict]:
    """将不重复的财务与研报子题按固定顺序配对；不把来源问题再计为独立样本。"""
    sql = [key for key in agent if refs[key]['category_code'] == 'sql']
    reports = [key for key in agent if refs[key]['category_code'] == 'single_table']
    if not 0 < count <= min(len(sql), len(reports)):
        raise ValueError('invalid_pair_count')
    questions, gold = {}, {}
    for left, right in zip(sql[:count], reports[:count]):
        key = f'PAIR-{left}-{right}'
        first, second = agent[left]['turns'][0], agent[right]['turns'][0]
        question = f'请分别完成以下两项独立查询。财务数据库：{first}；研报检索：{second}'
        questions[key] = {'task_id': key, 'turns': [question], 'mode': 'agent', 'endpoint': '/chat'}
        gold[key] = {**questions[key], 'category': '双工具独立查询', 'category_code': 'paired',
                     'parts': [refs[left], refs[right]], 'expected': [refs[left]['expected'], refs[right]['expected']]}
    return questions, gold


def _run(args: argparse.Namespace) -> int:
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    agent, rag, refs, targets = load_set(args.data)
    if args.action in ('pairs', 'parallel') or (args.action == 'score' and args.records and
            _read(args.records / 'plan.json').get('pair_count')):
        count = _read(args.records / 'plan.json')['pair_count'] if args.action == 'score' else args.pair_count
        agent, refs = build_pairs(agent, refs, count)
        rag, targets = {}, {}
        if args.action == 'pairs':
            args.output.mkdir(parents=True, exist_ok=False)
            dump_json(args.output / 'agent_questions.json', {'items': list(agent.values())})
            dump_json(args.output / 'private_reference.json', {'items': list(refs.values())})
            print(f'prepared {count} paired tasks')
            return 0
    if args.action == "score":
        return _rescore(args, refs, targets)
    args.output.mkdir(parents=True, exist_ok=False)
    launch = build_local_launch(ROOT, "a1_j2")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        if args.action == "baseline":
            report = _baseline(config, args, rag, refs, targets)
        else:
            if not args.preflight or not args.max_calls or args.max_calls <= 0:
                raise ValueError("live_requires_preflight_and_call_limit")
            report = _live(config, args, agent, rag, refs, targets)
    report["dataset_sha256"] = file_sha256(args.data / "manifest.json")
    dump_json(args.output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(report.get("completed") != report.get("scheduled"))


def register_expanded(sub: Any) -> None:
    """将扩展集评测接入统一入口。"""
    parser = sub.add_parser("expanded", help="按共享题号评测扩展集，原始结果仅存本地")
    parser.add_argument("action", choices=["baseline", "pilot", "full", "score", "pairs", "parallel"])
    parser.add_argument("--focus", nargs="+", help="pilot 可指定要复测的任务编号")
    parser.add_argument("--pair-count", type=int, default=12)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--max-calls", type=int)
    for name in ("data", "sidecar", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.set_defaults(func=_run)


def _overlap(events: list[dict]) -> bool:
    return any(a['trace_id'] == b['trace_id'] and max(a['started_perf'], b['started_perf'])
               < min(a['finished_perf'], b['finished_perf'])
               for a in events if a['stage'] == 'planner._run_financial'
               for b in events if b['stage'] == 'planner._run_research')


def _rankings(events: list[dict], points: dict) -> dict:
    by_stage = {e['stage']: e for e in events if e['status'] == 'completed'}
    raw = by_stage.get('retriever.retrieve', {}).get('output', {}).get('points', [])
    ranks = {'hybrid': [x['table_id'] for x in raw[:10]], 'rerank': []}
    if 'reranker.rerank' in by_stage:
        hits, _, _, mapping = by_stage['_build_candidate_contexts']['input']['args'][:4]
        for item in by_stage['reranker.rerank']['output'][:10]:
            i = item['index']
            hit = hits[mapping.get(str(i), i)]
            row = points.get(str(hit.get('id')), {})
            ranks['rerank'].append(row.get('table_id'))
    chosen = by_stage.get('_select_evidence', {}).get('output', [])
    if chosen:
        hits, _, _, mapping = by_stage['_select_evidence']['input']['args'][2:6]
        ranks['selected'] = [points.get(str(hits[mapping.get(str(item['index']), item['index'])].get('id')), {}).get('table_id')
                             for item in chosen[:10]]
    return ranks


def _financial_trace(events: list[dict]) -> dict | None:
    """只提取唯一一次成功财务调用的计算凭证，不保存完整工具日志。"""
    tools = [e for e in events if e['stage'] == 'planner._run_financial']
    if len(tools) != 1 or any(e['status'] != 'completed' for e in events):
        return None
    event = tools[0]
    raw = event.get('output')
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(raw, dict) or any(raw.get(k) for k in ('error', 'error_type', 'execution_error')):
        return None
    return {'stage': event['stage'], 'query': event['input']['args'][0],
            'content': raw.get('content'), 'contract': raw.get('calculation_contract')}


def _execution_ok(record: dict) -> bool:
    """验证执行凭据；零请求只允许关闭缓存的单轮、可追溯财务直出，正确性另评。"""
    if record['status'] != 'completed' or record.get('error'):
        return False
    if record['calls']:
        return all(c.get('status') == 200 for c in record['calls'])
    try:
        proof = record['financial_trace']
        contract = proof['contract']
        fact, = contract['facts']
        source = fact['source_verification']
        body = proof['content']
        question, = record['turns']
        return (record['arm'] == 'A3' and record['planner'] == 'LangGraphMultiAgentPlanner'
                and all(record['config'][key] is False for key in ('QUERY_CACHE_ENABLED', 'SEMANTIC_CACHE_ENABLED'))
                and proof['stage'] == 'planner._run_financial' and proof['query'] == question
                and record['answers'] == [body] and contract['version'] == 'money_facts_v1'
                and bool(contract['stock_code']) and contract['stock_code'] in question
                and str(contract['year']) in question and fact['field'] == 'net_profit'
                and fact['raw_value'] is not None and str(fact['raw_value']) in body
                and bool(source['source_file']) and source['source_file'] in body
                and source['physical_page_1based'] > 0 and f"第{source['physical_page_1based']}页" in body)
    except (KeyError, ValueError, TypeError):
        return False


def _live(config: Any, args: argparse.Namespace, agent: dict, rag: dict, refs: dict, targets: dict) -> dict:
    from contextlib import redirect_stdout
    from io import StringIO
    from uuid import uuid4

    from eval.benchmark_budget import ProviderBudgetExceeded, ProviderMeter
    from eval.expanded_scoring import score_answer
    from eval.optimization.optimization_factory import create_product_pipeline
    from eval.optimization.optimization_schedule import close_pipeline_resources, execute_pipeline_task, isolated_pipeline_config

    from threading import Lock
    import httpx
    import requests

    class Meter(ProviderMeter):
        def __init__(self) -> None:
            self.budget = {'authorization': 'expanded'}
            self.lock = Lock()
            self.calls = []

        def reserve(self, payload: dict) -> dict:
            """在发出请求前限制本批调用次数，不存储请求正文。"""
            with self.lock:
                if len(self.calls) >= args.max_calls:
                    raise ProviderBudgetExceeded('expanded_call_limit')
                record = {'model': payload.get('model')}
                self.calls.append(record)
                return record

        def finish(self, record: dict, **kwargs: Any) -> None:
            """只记录响应状态与用量。"""
            record.update(kwargs)

    checks = _read(args.preflight / 'summary.json')
    bound = _read(args.preflight / 'manifest.json')['inputs_sha256']
    if (not checks['index_alignment_verified'] or not checks['sql_four_tables_verified']
            or bound.get(str((args.sidecar / 'manifest.json').resolve())) != file_sha256(args.sidecar / 'manifest.json')
            or any(file_sha256(Path(name)) != digest for name, digest in bound.items())):
        raise ValueError('preflight_not_aligned')
    _, points = _points(args.sidecar)
    selected = list(agent)
    if args.action == 'pilot':
        selected = list(dict.fromkeys(next(k for k in agent if refs[k]['category'] == label)
                                       for label in ['单表', '财务SQL', '跨表', '证据不足', '跨期', '多轮']))
    if args.focus:
        if args.action != 'pilot' or not set(args.focus) <= agent.keys() or len(set(args.focus)) != len(args.focus):
            raise ValueError('invalid_focused_pilot')
        selected = args.focus
    plan = [(k, arm) for i, k in enumerate(selected) for arm in
            ((['R_current'] if k in rag else []) + (['A1', 'A3'] if i % 2 == 0 else ['A3', 'A1']))]
    manifest = {'schedule': plan, 'max_calls': args.max_calls,
              'dataset': file_sha256(args.data / 'manifest.json'), 'binding': bound,
              'pair_count': len(agent) if args.action == 'parallel' else 0,
              'profile': 'a1_j2', 'code': file_sha256(Path(__file__))}
    meter = Meter()
    pipelines, records = {}, []
    if args.records:
        previous = _read(args.records / 'plan.json')
        if (args.action != 'full' or previous['schedule'] != [list(pair) for pair in plan]
                or any(previous[k] != manifest[k] for k in ('dataset', 'binding', 'profile', 'pair_count'))
                or args.max_calls > previous['max_calls']):
            raise ValueError('incompatible_resume_plan')
        meter.calls.extend(_read(args.records / 'usage.json'))
        manifest['resume_plan_sha256'] = file_sha256(args.records / 'plan.json')
        manifest['previous_calls'] = len(meter.calls)
        if len(meter.calls) >= args.max_calls:
            raise ValueError('resume_budget_exhausted')
        for key, arm in plan:
            path = args.records / arm / (key + '.json')
            if not path.is_file():
                continue
            prior = _read(path)
            if (prior['task_id'], prior['arm'], prior['turns']) != (key, arm, refs[key]['turns']):
                raise ValueError('answer_identity_changed')
            if _execution_ok(prior):
                (args.output / arm).mkdir(exist_ok=True)
                (args.output / arm / path.name).write_bytes(path.read_bytes())
                records.append(prior)
        manifest['reused'] = len(records)
    dump_json(args.output / 'plan.json', manifest)
    run_id = uuid4().hex[:12]
    with patch.object(httpx.Client, 'send', httpx.Client.send), patch.object(requests.Session, 'send', requests.Session.send):
        meter.install()
        try:
            for key, arm in plan:
                if (args.output / arm / (key + '.json')).exists():
                    continue
                before = len(meter.calls)
                row = (rag if arm == 'R_current' else agent)[key]
                item = {'task_id': key, 'turns': row['turns'], 'arm': arm, 'user_id': f'{run_id}-{arm}-{key}'}
                with redirect_stdout(StringIO()):
                    if arm not in pipelines:
                        folder = args.output / arm
                        folder.mkdir(exist_ok=True)
                        pipelines[arm] = create_product_pipeline(isolated_pipeline_config(config, arm, folder))
                    result = execute_pipeline_task(pipelines[arm], item, points)
                capture = result['runtime_capture']
                events = capture['events']
                answers = [(t.get('result') or {}).get('content', '') for t in result['turns']]
                calls = meter.calls[before:]
                rec = {**item, 'answers': answers, 'status': result['status'], 'error': result.get('error_type'),
                       'elapsed': result['request_elapsed_seconds'], 'planner': result['actual_planner_class'],
                       'calls': calls, 'config': capture['configuration'], 'overlap': _overlap(events),
                       'references': [(t.get('result') or {}).get('references', []) for t in result['turns']],
                       'score': score_answer(refs[key], answers) if result['status'] == 'completed' else None}
                if not calls:
                    rec['financial_trace'] = _financial_trace(events)
                if arm == 'R_current':
                    rec['ranks'] = _rankings(events, points)
                dump_json(args.output / arm / (key + '.json'), rec)
                records.append(rec)
                print(key, arm, rec['status'], len(calls), round(rec['elapsed'], 2), flush=True)
                if not _execution_ok(rec) or len(meter.calls) >= args.max_calls:
                    break
        finally:
            for pipeline in pipelines.values():
                close_pipeline_resources(pipeline)
            dump_json(args.output / 'usage.json', meter.calls)
    return {'scheduled': len(plan), 'recorded': len(records), 'calls': len(meter.calls),
            'completed': sum(_execution_ok(r) for r in records)}


def _rescore(args: argparse.Namespace, refs: dict, targets: dict) -> int:
    """只从原始答案复算，保留未执行、失败和待复核分母。"""
    from collections import Counter
    from math import ceil
    from statistics import median

    from eval.expanded_scoring import score_answer

    plan = _read(args.records / 'plan.json')
    if plan['dataset'] != file_sha256(args.data / 'manifest.json'):
        raise ValueError('run_dataset_changed')
    rows, queue, ranks = [], [], {}
    seen = set()
    for key, arm in plan['schedule']:
        if (key, arm) in seen or arm not in {'R_current', 'A1', 'A3'} or key not in refs:
            raise ValueError('invalid_schedule')
        seen.add((key, arm))
        ref = refs[key]
        path = args.records / arm / (key + '.json')
        row = {'task_id': key, 'arm': arm, 'category': ref['category'], 'status': 'missing'}
        rows.append(row)
        if not path.is_file():
            continue
        record = _read(path)
        if (record['task_id'], record['arm'], record['turns']) != (key, arm, ref['turns']):
            raise ValueError('answer_identity_changed')
        calls = record['calls']
        tokens = [(c.get('usage') or {}).get('total_tokens') for c in calls]
        row.update(elapsed=record['elapsed'], overlap=record['overlap'], calls=len(calls),
                   tokens=sum(tokens) if None not in tokens else None, sha256=file_sha256(path))
        if not _execution_ok(record):
            row['status'] = 'error'
            continue
        row.update(score_answer(ref, record['answers']))
        if arm == 'R_current':
            ranks[key] = record['ranks']
        if row['status'] == 'review':
            queue.append({**row, 'turns': ref['turns'], 'answers': record['answers'], 'expected': ref['expected']})
    report = {'scorer_sha256': file_sha256(Path(__file__).with_name('expanded_scoring.py')),
              'planned': len(rows), 'review': len(queue), 'arms': {}, 'retrieval': {}}
    for arm in ('R_current', 'A1', 'A3'):
        group = [r for r in rows if r['arm'] == arm]
        timed = [r for r in group if r['status'] not in {'missing', 'error'}]
        elapsed = sorted(r['elapsed'] for r in timed)
        report['arms'][arm] = {
            'n': len(group), 'counts': dict(Counter(r['status'] for r in group)),
            'numeric_true_false_unknown': [sum(r.get('numeric_match') is val for r in timed) for val in (True, False, None)],
            'source_text_matches': sum(r.get('source_match') is True for r in timed),
            'overlap': sum(r['overlap'] for r in timed), 'timed_n': len(timed),
            'p50_s': median(elapsed) if elapsed else None,
            'p95_s': elapsed[ceil(len(elapsed) * .95) - 1] if elapsed else None,
            'tokens_reported': sum(r['tokens'] or 0 for r in timed),
            'tokens_missing_tasks': sum(r['tokens'] is None for r in timed),
        }
    if ranks:
        for stage in ('hybrid', 'rerank', 'selected'):
            if stage == 'selected' and not any('selected' in v for v in ranks.values()):
                continue
            report['retrieval'][stage] = retrieval_scores({k: v.get(stage, []) for k, v in ranks.items()},
                                                          {k: targets[k] for k in ranks})
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('summary', report), ('details', rows), ('review_queue', queue)]:
        dump_json(args.output / (name + '.json'), data)
    print(json.dumps(report, ensure_ascii=False))
    return 0
