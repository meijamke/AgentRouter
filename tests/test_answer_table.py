"""answer_table.py 离线答案表 schema 的单测。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from answer_table import AnswerEntry, AnswerTable, new_answer_table


def test_answer_entry_shape():
    e = AnswerEntry(correct=True, input_tokens=100, output_tokens=50, latency_ms=123.4)
    assert e.correct is True
    assert e.input_tokens == 100
    assert e.output_tokens == 50
    assert e.latency_ms == 123.4


def test_answer_entry_immutable():
    e = AnswerEntry(True, 1, 1, 1.0)
    with pytest.raises(FrozenInstanceError):
        e.correct = False  # type: ignore[misc]


def test_answer_entry_rejects_negative_fields():
    with pytest.raises(ValueError):
        AnswerEntry(False, -1, 0, 0.0)
    with pytest.raises(ValueError):
        AnswerEntry(False, 0, -1, 0.0)
    with pytest.raises(ValueError):
        AnswerEntry(False, 0, 0, -1.0)


def test_answer_entry_correct_is_optional_placeholder():
    # ④a 跑分管道先占位 correct=None，④b 再回填 True/False。
    e = AnswerEntry()
    assert e.correct is None
    assert e.input_tokens == 0
    assert e.output_tokens == 0
    assert e.latency_ms == 0.0


def test_answer_table_keying_prefix_then_model():
    table: AnswerTable = new_answer_table()
    assert table == {}
    table["prefix_0"] = {
        "model:qwen2.5-7b:v1": AnswerEntry(True, 10, 5, 42.0),
    }
    assert table["prefix_0"]["model:qwen2.5-7b:v1"].correct is True
