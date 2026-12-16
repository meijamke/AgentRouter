"""evaluator.py 判对错模块的单测（mock judge 客户端，无网络无密钥）。

注意：这里的 fake 只用于**单测逻辑**（解析/分派/回填/断点续判），不是验收结果；
真实 correct 必须走真实 judge 模型 API（见 PR 自审报告），单测绝不伪造验收数据。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from answer_table import AnswerEntry
from evaluator import (
    DEFAULT_JUDGE_MODEL_ID,
    EXECUTION_PATHS,
    EvaluateSummary,
    _parse_judge_json,
    answer_table_with_correct,
    evaluate_runs,
    judge_open_ended,
    judge_record,
    load_verdict_map,
)
from scoring_pipeline import ApiResult


def _record(benchmark: str = "qmsum") -> dict:
    return {
        "id": "case_0",
        "benchmark": benchmark,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "## Meeting transcript\nAlice: cache TTL five minutes.\n\n## Query\nWhat TTL?\n"},
        ],
    }


class FakeJudgeClient:
    """mock judge 模型：按参数回传预设 raw_output。"""

    def __init__(self, raw: str | None = None, status: str = "ok", error: str | None = None) -> None:
        self.calls: list[tuple[str, list[dict]]] = []
        self.raw = raw
        self.status = status
        self.error = error

    def complete(self, model_id: str, messages) -> ApiResult:
        self.calls.append((model_id, list(messages)))
        if self.status != "ok":
            return ApiResult(status=self.status, error=self.error or "")
        return ApiResult(status="ok", raw_output=self.raw or "")


# ---------------------------------------------------------------- JSON 解析


def test_parse_judge_json_plain_object():
    assert _parse_judge_json('{"passed": true}') == {"passed": True}


def test_parse_judge_json_fenced():
    assert _parse_judge_json('```json\n{"passed": false}\n```') == {"passed": False}


def test_parse_judge_json_rejects_trailing_prose():
    # 前缀 + 一个完整 JSON + 后面还有内容 → 拒绝（不猜裁决）。
    assert _parse_judge_json('Sure! {"passed": true} extra') is None


def test_parse_judge_json_rejects_non_dict():
    assert _parse_judge_json("[1,2,3]") is None
    assert _parse_judge_json("not json at all") is None


# ---------------------------------------------------------------- open-ended judge


def test_judge_open_ended_passes_verdict():
    client = FakeJudgeClient(
        raw='{"passed": true, "faithfulness": true, "appropriateness": true, '
        '"completeness": true, "evidence_conflict": false, "uncertain": false, "reason": "ok"}'
    )
    verdict = judge_open_ended(_record("qmsum"), "The cache TTL is five minutes.", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
    assert verdict.correct is True
    assert verdict.method == "qmsum_open_ended_judge"
    assert verdict.evidence["faithfulness"] is True
    assert len(client.calls) == 1


def test_judge_open_ended_false_verdict():
    client = FakeJudgeClient(
        raw='{"passed": false, "faithfulness": false, "appropriateness": true, '
        '"completeness": false, "evidence_conflict": true, "uncertain": false, "reason": "conflict"}'
    )
    verdict = judge_open_ended(_record("mtrag"), "invented answer", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
    assert verdict.correct is False
    assert verdict.method == "mtrag_open_ended_judge"


def test_judge_open_ended_invalid_json_is_unjudgeable():
    client = FakeJudgeClient(raw="I think it is correct.")
    verdict = judge_open_ended(_record("qmsum"), "answer", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
    assert verdict.correct is None
    assert "JSON" in verdict.reason


def test_judge_open_ended_failed_call_is_unjudgeable():
    client = FakeJudgeClient(status="error", error="boom")
    verdict = judge_open_ended(_record("qmsum"), "answer", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
    assert verdict.correct is None
    assert "boom" in verdict.reason


def test_judge_open_ended_missing_passed_is_unjudgeable():
    client = FakeJudgeClient(raw='{"faithfulness": true}')
    verdict = judge_open_ended(_record("qmsum"), "answer", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
    assert verdict.correct is None


# ---------------------------------------------------------------- 分派


def test_judge_record_dispatch_open_ended():
    client = FakeJudgeClient(raw='{"passed": true, "faithfulness": true, "appropriateness": true, '
                                '"completeness": true, "evidence_conflict": false, "uncertain": false, "reason": ""}')
    for benchmark in ("qmsum", "mtrag"):
        verdict = judge_record(_record(benchmark), "answer", client=client,
                               judge_model_id=DEFAULT_JUDGE_MODEL_ID)
        assert verdict.correct is True


def test_judge_record_execution_workloads_marked_unjudgeable():
    # 执行型 workload 不需要 client，判不了并给最小路径。
    for benchmark in ("swebench", "bfcl", "pinchbench"):
        verdict = judge_record(_record(benchmark), "some raw output", client=None)
        assert verdict.correct is None
        assert verdict.method == EXECUTION_PATHS[benchmark]["method"]
        assert "minimal_path" in verdict.evidence
        assert verdict.evidence["minimal_path"].strip()


def test_judge_record_unknown_workload():
    verdict = judge_record(_record("nope"), "x", client=None)
    assert verdict.correct is None
    assert "未知" in verdict.reason


# ---------------------------------------------------------------- 回填管道


def _run(prefix_id: str, model_id: str, status: str = "ok", raw: str = "answer") -> dict:
    return {
        "prefix_id": prefix_id,
        "model_id": model_id,
        "status": status,
        "raw_output": raw,
        "input_tokens": 100,
        "output_tokens": 50,
        "latency_ms": 123.0,
    }


def test_evaluate_runs_backfills_correct_and_carries_tokens(tmp_path: Path):
    client = FakeJudgeClient(
        raw='{"passed": true, "faithfulness": true, "appropriateness": true, '
        '"completeness": true, "evidence_conflict": false, "uncertain": false, "reason": ""}'
    )
    records = {"case_0": _record("qmsum"), "case_1": _record("swebench")}
    verdicts = tmp_path / "verdicts.jsonl"
    summary = evaluate_runs(
        records,
        [
            _run("case_0", "model:qwen2.5-7b:v1"),          # ok qmsum → judge True
            _run("case_1", "model:qwen2.5-7b:v1", status="timeout", raw=""),  # failed → False
            _run("case_2", "model:qwen2.5-7b:v1", status="ok"),  # 缺 record → None
        ],
        client=client,
        judge_model_id=DEFAULT_JUDGE_MODEL_ID,
        verdicts_path=verdicts,
    )
    assert summary.new_verdicts == 3
    assert summary.correct_true == 1
    assert summary.correct_false == 1
    assert summary.unjudgeable == 1

    final = load_verdict_map(verdicts)
    assert final[("case_0", "model:qwen2.5-7b:v1")]["correct"] is True
    assert final[("case_1", "model:qwen2.5-7b:v1")]["correct"] is False
    assert final[("case_2", "model:qwen2.5-7b:v1")]["correct"] is None

    table = answer_table_with_correct(
        [_run("case_0", "model:qwen2.5-7b:v1")],
        final.values(),
    )
    entry: AnswerEntry = table["case_0"]["model:qwen2.5-7b:v1"]
    assert entry.correct is True
    assert entry.input_tokens == 100
    assert entry.output_tokens == 50
    assert entry.latency_ms == 123.0


def test_evaluate_runs_resume_skips_judged(tmp_path: Path):
    client = FakeJudgeClient(
        raw='{"passed": true, "faithfulness": true, "appropriateness": true, '
        '"completeness": true, "evidence_conflict": false, "uncertain": false, "reason": ""}'
    )
    records = {"case_0": _record("qmsum")}
    verdicts = tmp_path / "verdicts.jsonl"
    runs = [_run("case_0", "model:qwen2.5-7b:v1")]

    evaluate_runs(records, runs, client=client, verdicts_path=verdicts)
    assert len(client.calls) == 1

    # 二次运行：全部跳过，不再调用 judge（不重复付费）。
    client2 = FakeJudgeClient()
    summary2 = evaluate_runs(records, runs, client=client2, verdicts_path=verdicts)
    assert summary2.new_verdicts == 0
    assert summary2.skipped == 1
    assert len(client2.calls) == 0


def test_answer_table_keeps_none_without_verdict():
    table = answer_table_with_correct(
        [_run("case_0", "model:qwen2.5-7b:v1")],
        [],  # 无判定
    )
    assert table["case_0"]["model:qwen2.5-7b:v1"].correct is None


def test_load_verdict_map_skips_half_written_trailing_line(tmp_path: Path):
    # 半写行读入不崩，已判记录保留 → 断点续判不失效。
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text(
        '{"prefix_id": "case_0", "model_id": "m1", "correct": true}\n'
        '{"prefix_id": "case_1", "model_id": "m1", "correc',  # 半写行
        encoding="utf-8",
    )
    latest = load_verdict_map(verdicts)
    assert set(latest) == {("case_0", "m1")}
    assert latest[("case_0", "m1")]["correct"] is True