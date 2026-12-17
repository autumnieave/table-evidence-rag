"""utils.query_cache 查询缓存单元测试（纯逻辑，SQLite 本地，不依赖外部服务）。"""

import time
from types import SimpleNamespace
import pytest

from utils.query_cache import SQLiteQueryCache, answer_cache_namespace, make_cache_key


def test_adaptive_evidence_cache_isolated_from_legacy_and_budget_changes() -> None:
    from types import SimpleNamespace

    config = SimpleNamespace(ADAPTIVE_EVIDENCE_ENABLED=False)
    legacy = answer_cache_namespace("agent", "user", config)
    config.ADAPTIVE_EVIDENCE_MAX_ROUNDS = 0
    assert answer_cache_namespace("agent", "user", config) == legacy
    config.ADAPTIVE_EVIDENCE_ENABLED = True
    enabled = answer_cache_namespace("agent", "user", config)
    assert enabled != legacy
    config.ADAPTIVE_EVIDENCE_MAX_ROUNDS = 1
    assert answer_cache_namespace("agent", "user", config) != enabled


@pytest.mark.parametrize("field,value", [
    ("TABLE_EVIDENCE_REPAIR_ENABLED", False),
    ("EVIDENCE_SELECTION_ENABLED", False),
    ("EVIDENCE_MIN_RERANK_SCORE", 0.7),
    ("QUERY_CACHE_VERSION", "another-version"),
    ("GENERATOR_CONTEXT_TOP_N", 3),
    ("AGENT_RELIABILITY_ENABLED", True),
])
def test_answer_cache_isolates_evidence_versions_and_configurations(field: str, value: object) -> None:
    config = SimpleNamespace()
    original = answer_cache_namespace("agent", "user1", config)
    assert original == answer_cache_namespace("agent", "user1", config)
    assert original != "agent:user1"
    setattr(config, field, value)
    assert answer_cache_namespace("agent", "user1", config) != original
    assert answer_cache_namespace("rag", "user1", config) != answer_cache_namespace("agent", "user1", config)
    assert answer_cache_namespace("agent", "user2", config) != answer_cache_namespace("agent", "user1", config)


def test_make_cache_key_deterministic():
    k1 = make_cache_key("fin-native", "user-1", "云南白药2024年营收")
    k2 = make_cache_key("fin-native", "user-1", "云南白药2024年营收")
    assert k1 == k2
    assert len(k1) == 40  # sha1 hex


def test_make_cache_key_differs():
    assert make_cache_key("chat", "rag", "u1", "q") != make_cache_key("chat", "rag", "u1", "q2")


def test_set_get_roundtrip(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=3600)
    key = make_cache_key("fin-native", "u1", "q1")
    data = {"content": "分析文本", "image": ["result/a.jpg"], "sql": "SELECT 1"}
    cache.set(key, data)
    assert cache.get(key) == data


def test_get_miss_returns_none(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=3600)
    assert cache.get(make_cache_key("x", "nobody")) is None


def test_expired_entry_removed(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=1)
    key = make_cache_key("fin-native", "u1", "q")
    cache.set(key, {"content": "x"}, ttl=1)
    assert cache.get(key) == {"content": "x"}
    time.sleep(1.1)
    assert cache.get(key) is None


def test_ttl_zero_never_expires(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=1)
    key = make_cache_key("fin-native", "u1", "q")
    cache.set(key, {"content": "x"}, ttl=0)
    time.sleep(0.2)
    assert cache.get(key) == {"content": "x"}


def test_clear_removes_all(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=3600)
    cache.set(make_cache_key("a"), {"content": "1"})
    cache.set(make_cache_key("b"), {"content": "2"})
    assert cache.clear() == 2
    assert cache.get(make_cache_key("a")) is None


def test_bad_payload_returns_none(tmp_path):
    cache = SQLiteQueryCache(db_path=str(tmp_path / "qc.db"), ttl=3600)
    key = make_cache_key("bad")
    conn = cache._conn()
    conn.execute(
        "INSERT OR REPLACE INTO query_cache(key, payload, created_at, expires_at) VALUES(?,?,?,?)",
        (key, "{not json", time.time(), time.time() + 3600),
    )
    conn.commit()
    assert cache.get(key) is None
