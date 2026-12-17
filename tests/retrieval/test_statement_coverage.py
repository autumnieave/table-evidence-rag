"""跨表证据回补与来源边界。"""
from core.source_tables import parse_source_tables
from core.table_evidence import _explicit_rows
from core.rerankers import select_query_evidence


Q = '请从《甲公司年报》查资产负债表的2025E列“现金”、利润表的2025E列“收入”。'


def _table(name: str, label: str) -> str:
    return (f'<table><tr><td>{name}(百万元)</td><td>2024A</td><td>2025E</td></tr>'
            f'<tr><td>{label}</td><td>11</td><td>12</td></tr></table>')


def test_explicit_statement_uniqueness_and_period() -> None:
    a, b = _table('资产负债表', '现金'), _table('利润表', '收入')
    assert set(_explicit_rows(Q, parse_source_tables(a+b))) == {0, 1}
    assert set(_explicit_rows(Q, parse_source_tables(a+b+a))) == {1}
    assert not _explicit_rows(Q.replace('2025E', '2025A'), parse_source_tables(a+b))
    assert not _explicit_rows(Q, parse_source_tables(a.replace('现金', '现金等价物')))


def test_reserved_slots_keep_scope_and_threshold() -> None:
    candidates = [{'payload': {'source': name+'.md', 'content': str(i), 'source_table_binding': {'table_index': i},
                               'table_evidence': {'explicit_row': {'requirement': key}}}}
                  for i, (name, key) in enumerate([('甲公司年报','现金'), ('甲公司年报','现金'),
                                                  ('甲公司年报','收入'), ('乙公司年报','收入')])]
    ranked = [{'index': i, 'relevance_score': .9} for i in [3, 0, 1]]
    rows = select_query_evidence(Q, ranked, candidates, 2, 1, refine=True)
    assert [r['index'] for r in rows] == [0, 2]
    assert rows[1]['relevance_score'] is None
    assert [r['index'] for r in select_query_evidence(Q, ranked, candidates, 2, 1, refine=True, min_score=.5)] == [0, 1]
