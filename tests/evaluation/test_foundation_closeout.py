"""抽取准备与独立参考隔离的离线回归。"""

import json
from pathlib import Path

import pytest

from eval.foundation.foundation_closeout import audit_extraction_reference


def test_reference_check_keeps_gold_out_of_runtime_input(tmp_path: Path) -> None:
    request = {
        "report_id": "sample", "request_id": "sample-01", "stage": "field_extraction", "sheet": "资产负债表",
        "original_payload": {"messages": [{"role": "user", "content": "资产总计 14,222,253,668.62 元"}]},
    }
    summary = {"reports": [{"report_id": "sample", "source_sha256": "source-hash"}], "runtime_request_files": ["request.json"]}
    for name, data in (("request.json", request), ("summary.json", summary)):
        (tmp_path / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    before = (tmp_path / "request.json").read_bytes()
    reference = {"review_kind": "offline_fixture", "reports": [{
        "report_id": "sample", "source_sha256": "source-hash", "fields": [{
            "sheet": "资产负债表", "field": "asset_total_assets", "original_yuan": "14222253668.62",
        }],
    }]}
    result = audit_extraction_reference(tmp_path, reference)
    assert result["checks"][0]["expected_stored_10k_yuan"] == "1422225.37"
    assert result["reference_not_sent_to_model"] and result["model_calls"] == 0
    assert (tmp_path / "request.json").read_bytes() == before
    reference["reports"][0]["fields"][0]["original_yuan"] = "999999.99"
    with pytest.raises(ValueError, match="value_missing"):
        audit_extraction_reference(tmp_path, reference)


def test_reference_source_mismatch_blocks_even_if_value_present(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({
        "reports": [{"report_id": "sample", "source_sha256": "actual"}], "runtime_request_files": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="pdf_hash_mismatch"):
        audit_extraction_reference(tmp_path, {"reports": [{"report_id": "sample", "source_sha256": "other"}]})
