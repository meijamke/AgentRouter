"""storage.iter_jsonl 的容错读取单测（M5：半写行击穿断点续跑）。"""

from __future__ import annotations

import pytest

from storage import iter_jsonl


def _write(path, *lines: str) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def test_missing_file_returns_empty(tmp_path):
    assert iter_jsonl(tmp_path / "nope.jsonl") == []


def test_reads_valid_records_in_order_and_skips_blank_lines(tmp_path):
    p = tmp_path / "runs.jsonl"
    _write(p, '{"a": 1}', "", "   ", '{"b": 2}', '{"c": 3}')
    assert iter_jsonl(p) == [{"a": 1}, {"b": 2}, {"c": 3}]


def test_default_skips_half_written_trailing_line(tmp_path):
    # 模拟进程写一行写到一半被 kill：最后一行缺闭合花括号。
    p = tmp_path / "runs.jsonl"
    _write(p, '{"prefix_id": "ok", "status": "ok"}', '{"prefix_id": "half')
    # 不崩溃，坏行被跳过，前面的完整记录保留 → 断点续跑不失效。
    assert iter_jsonl(p) == [{"prefix_id": "ok", "status": "ok"}]


def test_skips_invalid_json_in_the_middle(tmp_path):
    p = tmp_path / "runs.jsonl"
    _write(p, '{"a": 1}', "{not json at all", '{"c": 3}')
    assert iter_jsonl(p) == [{"a": 1}, {"c": 3}]


def test_skips_non_dict_top_level_by_default(tmp_path):
    p = tmp_path / "runs.jsonl"
    _write(p, '{"a": 1}', "[1, 2, 3]", '{"c": 3}')
    assert iter_jsonl(p) == [{"a": 1}, {"c": 3}]


def test_raise_mode_reports_file_and_line(tmp_path):
    p = tmp_path / "runs.jsonl"
    _write(p, '{"a": 1}', "{half")
    with pytest.raises(ValueError) as excinfo:
        iter_jsonl(p, on_bad_line="raise")
    assert "runs.jsonl" in str(excinfo.value)
    assert ":2" in str(excinfo.value)


def test_raise_mode_rejects_non_dict_top_level(tmp_path):
    p = tmp_path / "runs.jsonl"
    _write(p, '{"a": 1}', "[1, 2]")
    with pytest.raises(ValueError) as excinfo:
        iter_jsonl(p, on_bad_line="raise")
    assert "顶层必须是 JSON 对象" in str(excinfo.value)