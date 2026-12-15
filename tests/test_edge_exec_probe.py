"""M3-⑧ edge_exec_probe.py 探测逻辑单测（合成记录 + fake 产出/判定，无网络无真实模型）。

覆盖：
- ``required_materialized_fields``：各 benchmark 的执行验证前置字段；
- ``run_probe``：数据未就绪 / 推理失败 / 能执行(correct True/False) / 不能执行(correct None)
  / 判定异常 五种状态的编排归类，以及多档 × 多样本循环；
- ``summarize_tier`` / ``summarize_all`` / ``TierProbeSummary.verdict``：能执行 / 不能执行 /
  无法判定 三种单档结论的阈值；
- ``edge_executable_by_record``：逐档 → 逐记录的 OOD ``edge_executable`` 折合；
- ``build_report`` / ``render_report``：结构化报告（JSON）+ 人读报告（Markdown）模板；
- ``DefaultProducer``：swebench 追加约束指令、推理失败/异常如实记 error；
- ``write_report_json``：报告落盘可解析。
"""

from __future__ import annotations

import json
from pathlib import Path

from edge_exec_probe import (
    STATUS_DATA_MISSING,
    STATUS_EXECUTABLE,
    STATUS_INFER_FAILED,
    STATUS_JUDGE_FAILED,
    STATUS_NOT_EXECUTABLE,
    VERDICT_CANNOT_EXECUTE,
    VERDICT_CAN_EXECUTE,
    VERDICT_UNDETERMINED,
    CandidateOutput,
    DefaultProducer,
    SampleProbeResult,
    TierProbeSummary,
    build_report,
    edge_executable_by_record,
    render_report,
    required_materialized_fields,
    run_probe,
    summarize_all,
    summarize_tier,
    write_report_json,
)
from execution_agent import ExecutionVerdict, SWEBENCH_PATCH_INSTRUCTION


# ---------------------------------------------------------------- 工具

def _record(benchmark: str = "swebench", **extra) -> dict:
    record = {
        "id": f"{benchmark}__a",
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": "fix the bug"}],
    }
    record.update(extra)
    return record


def _judge(correct: bool | None, *, reason: str = "", evidence: dict | None = None):
    def judge(benchmark, record=None, raw_output="", tool_calls=(), work_dir=None):
        return ExecutionVerdict(correct, "fake_method", reason, evidence or {})

    return judge


class _FakeProducer:
    def __init__(self, outputs: dict | None = None, *, raise_on: set | None = None) -> None:
        self.outputs = outputs or {}
        self.raise_on = raise_on or set()
        self.calls: list[tuple[str, str]] = []

    def produce(self, record, tier) -> CandidateOutput:
        self.calls.append((record.get("id", ""), tier))
        if tier in self.raise_on:
            raise RuntimeError("endpoint down")
        return self.outputs.get(tier, CandidateOutput(status="ok", raw_output="out"))


# ---------------------------------------------------------------- 数据就绪判定

def test_required_materialized_fields_per_benchmark():
    assert required_materialized_fields("swebench") == ("base_commit",)
    assert required_materialized_fields("bfcl") == ("ground_truth", "initial_config")
    assert required_materialized_fields("pinchbench") == ("grade_score",)
    assert required_materialized_fields("unknown") == ()


# ---------------------------------------------------------------- run_probe 编排

def test_run_probe_data_missing_when_materialize_fields_absent():
    # swebench 缺 base_commit → 数据未就绪，不触达 produce/judge。
    producer = _FakeProducer()
    results = run_probe([_record("swebench")], ["weak"], producer, _judge(True))
    assert len(results) == 1
    assert results[0].status == STATUS_DATA_MISSING
    assert results[0].correct is None
    assert "base_commit" in results[0].reason
    assert producer.calls == []  # 未调用模型


def test_run_probe_infer_failed_when_produce_returns_error():
    producer = _FakeProducer({"weak": CandidateOutput(status="error", error="timeout")})
    results = run_probe(
        [_record("swebench", base_commit="a" * 40)], ["weak"], producer, _judge(True)
    )
    assert results[0].status == STATUS_INFER_FAILED
    assert "timeout" in results[0].reason


def test_run_probe_infer_failed_when_produce_raises():
    producer = _FakeProducer(raise_on={"weak"})
    results = run_probe(
        [_record("swebench", base_commit="a" * 40)], ["weak"], producer, _judge(True)
    )
    assert results[0].status == STATUS_INFER_FAILED
    assert "endpoint down" in results[0].reason


def test_run_probe_executable_correct_true_and_false():
    producer = _FakeProducer()
    record = _record("swebench", base_commit="a" * 40)
    results_true = run_probe([record], ["weak"], producer, _judge(True))
    assert results_true[0].status == STATUS_EXECUTABLE
    assert results_true[0].correct is True

    results_false = run_probe([record], ["weak"], producer, _judge(False))
    assert results_false[0].status == STATUS_EXECUTABLE
    assert results_false[0].correct is False


def test_run_probe_not_executable_when_judge_cannot_verify():
    producer = _FakeProducer()
    record = _record("swebench", base_commit="a" * 40)
    results = run_probe(
        [record], ["weak"], producer, _judge(None, reason="raw_output 不是 unified diff")
    )
    assert results[0].status == STATUS_NOT_EXECUTABLE
    assert results[0].correct is None
    assert "不是 unified diff" in results[0].reason


def test_run_probe_judge_failed_when_judge_raises():
    def boom(benchmark, record=None, raw_output="", tool_calls=(), work_dir=None):
        raise ValueError("judge bug")

    producer = _FakeProducer()
    results = run_probe(
        [_record("swebench", base_commit="a" * 40)], ["weak"], producer, boom
    )
    assert results[0].status == STATUS_JUDGE_FAILED
    assert "judge bug" in results[0].reason


def test_run_probe_iterates_all_tiers_and_records():
    producer = _FakeProducer()
    records = [
        _record("swebench", base_commit="a" * 40),
        _record("bfcl", ground_truth=[[]], initial_config={}),
        _record("pinchbench", grade_score=0.9),
    ]
    results = run_probe(records, ["weak", "medium", "strong"], producer, _judge(True))
    assert len(results) == 9  # 3 档 × 3 样本
    assert {(r.tier, r.benchmark) for r in results} == {
        (t, b) for t in ("weak", "medium", "strong") for b in ("swebench", "bfcl", "pinchbench")
    }
    assert all(r.status == STATUS_EXECUTABLE and r.correct is True for r in results)


def test_run_probe_judge_receives_candidate_output():
    producer = _FakeProducer({"weak": CandidateOutput(status="ok", raw_output="PATCH", tool_calls=({"function": {"name": "f"}},))})
    seen: dict = {}

    def spy(benchmark, record=None, raw_output="", tool_calls=(), work_dir=None):
        seen["raw_output"] = raw_output
        seen["tool_calls"] = list(tool_calls)
        return ExecutionVerdict(True, "spy", "")

    run_probe([_record("bfcl", ground_truth=[[]], initial_config={})], ["weak"], producer, spy)
    assert seen["raw_output"] == "PATCH"
    assert seen["tool_calls"] == [{"function": {"name": "f"}}]


# ---------------------------------------------------------------- 汇总与结论

def _summary(**overrides) -> TierProbeSummary:
    base = dict(
        tier="weak", n_total=0, n_executable=0, n_not_executable=0,
        n_data_missing=0, n_infer_failed=0, n_judge_failed=0, n_correct=0, n_incorrect=0,
    )
    base.update(overrides)
    return TierProbeSummary(**base)


def test_tier_verdict_can_execute_when_any_executable():
    assert _summary(n_total=3, n_executable=1, n_not_executable=2).verdict == VERDICT_CAN_EXECUTE


def test_tier_verdict_cannot_execute_when_only_not_executable():
    assert _summary(n_total=3, n_not_executable=3).verdict == VERDICT_CANNOT_EXECUTE


def test_tier_verdict_undetermined_when_all_undetermined_or_empty():
    assert _summary(n_total=3, n_data_missing=3).verdict == VERDICT_UNDETERMINED
    assert _summary(n_total=3, n_infer_failed=2, n_judge_failed=1).verdict == VERDICT_UNDETERMINED
    assert _summary(n_total=0).verdict == VERDICT_UNDETERMINED


def test_summarize_tier_counts_and_undetermined():
    results = [
        SampleProbeResult("weak", "a", "swebench", STATUS_EXECUTABLE, True, "", {}),
        SampleProbeResult("weak", "b", "swebench", STATUS_EXECUTABLE, False, "", {}),
        SampleProbeResult("weak", "c", "swebench", STATUS_NOT_EXECUTABLE, None, "x", {}),
        SampleProbeResult("weak", "d", "swebench", STATUS_DATA_MISSING, None, "y", {}),
        SampleProbeResult("weak", "e", "swebench", STATUS_INFER_FAILED, None, "z", {}),
        SampleProbeResult("weak", "f", "swebench", STATUS_JUDGE_FAILED, None, "w", {}),
        SampleProbeResult("medium", "a", "swebench", STATUS_EXECUTABLE, True, "", {}),
    ]
    summary = summarize_tier("weak", results)
    assert summary.n_total == 6
    assert summary.n_executable == 2
    assert summary.n_not_executable == 1
    assert summary.n_correct == 1
    assert summary.n_incorrect == 1
    assert summary.n_undetermined == 3
    assert summary.verdict == VERDICT_CAN_EXECUTE

    all_summaries = summarize_all(results, ["weak", "medium"])
    assert set(all_summaries) == {"weak", "medium"}
    assert all_summaries["medium"].n_total == 1
    assert all_summaries["medium"].verdict == VERDICT_CAN_EXECUTE


# ---------------------------------------------------------------- OOD 折合

def test_edge_executable_by_record_true_if_any_tier_executable():
    results = [
        SampleProbeResult("weak", "r1", "swebench", STATUS_NOT_EXECUTABLE, None, "", {}),
        SampleProbeResult("medium", "r1", "swebench", STATUS_EXECUTABLE, True, "", {}),
        SampleProbeResult("weak", "r2", "swebench", STATUS_DATA_MISSING, None, "", {}),
    ]
    assert edge_executable_by_record(results) == {"r1": True, "r2": None}


def test_edge_executable_by_record_false_when_probed_but_not_executable():
    results = [
        SampleProbeResult("weak", "r1", "swebench", STATUS_NOT_EXECUTABLE, None, "", {}),
        SampleProbeResult("medium", "r1", "swebench", STATUS_NOT_EXECUTABLE, None, "", {}),
    ]
    assert edge_executable_by_record(results) == {"r1": False}


# ---------------------------------------------------------------- 报告模板

def test_build_report_has_sections_and_note():
    results = [
        SampleProbeResult("weak", "r1", "swebench", STATUS_EXECUTABLE, True, "ok", {"f2p_passed": 2}),
    ]
    summaries = summarize_all(results, ["weak", "medium", "strong"])
    report = build_report(summaries, results)

    assert set(report["tier_summaries"]) == {"weak", "medium", "strong"}
    assert report["tier_summaries"]["weak"]["verdict"] == VERDICT_CAN_EXECUTE
    assert report["samples"][0]["correct"] is True
    assert report["samples"][0]["evidence"] == {"f2p_passed": 2}
    assert report["edge_executable_by_record"] == {"r1": True}
    assert "上云" in report["capability_boundary_note"]


def test_render_report_contains_per_tier_verdict_and_boundary_note():
    results = [
        SampleProbeResult("weak", "r1", "swebench", STATUS_EXECUTABLE, True, "ok", {}),
        SampleProbeResult("medium", "r2", "swebench", STATUS_NOT_EXECUTABLE, None, "no patch", {}),
        SampleProbeResult("strong", "r3", "swebench", STATUS_DATA_MISSING, None, "missing", {}),
    ]
    summaries = summarize_all(results, ["weak", "medium", "strong"])
    text = render_report(summaries, results)

    assert "能执行" in text and "不能执行" in text
    assert "能力边界" in text and "上云" in text
    assert "weak" in text and "medium" in text and "strong" in text
    assert "no patch" in text and "missing" in text


def test_render_report_empty_template():
    summaries = summarize_all([], ["weak", "medium", "strong"])
    text = render_report(summaries, [])
    assert "（无样本）" in text
    assert text.count("### ") == 3  # 三档各一段


def test_write_report_json_roundtrip(tmp_path: Path):
    report = build_report(
        summarize_all(
            [SampleProbeResult("weak", "r1", "swebench", STATUS_EXECUTABLE, True, "", {})],
            ["weak"],
        ),
        [SampleProbeResult("weak", "r1", "swebench", STATUS_EXECUTABLE, True, "", {})],
    )
    path = tmp_path / "sub" / "report.json"
    write_report_json(str(path), report)
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    assert loaded["samples"][0]["correct"] is True


# ---------------------------------------------------------------- DefaultProducer

class _FakeClient:
    def __init__(self, result) -> None:
        self.result = result
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, model_id, messages):
        self.calls.append((model_id, list(messages)))
        return self.result


def _api_result(**kwargs) -> object:
    base = {"status": "ok", "raw_output": "out", "tool_calls": (), "error": None}
    base.update(kwargs)

    class _R:
        pass

    r = _R()
    for k, v in base.items():
        setattr(r, k, v)
    return r


def test_default_producer_appends_swebench_instruction():
    client = _FakeClient(_api_result())
    producer = DefaultProducer({"weak": client}, {"weak": "qwen3:0.6b"})
    out = producer.produce(_record("swebench", base_commit="a" * 40), "weak")

    assert out.status == "ok"
    assert out.raw_output == "out"
    model_id, messages = client.calls[0]
    assert model_id == "qwen3:0.6b"
    assert messages[-1] == {"role": "user", "content": SWEBENCH_PATCH_INSTRUCTION}


def test_default_producer_passes_through_non_swebench():
    client = _FakeClient(_api_result(tool_calls=({"function": {"name": "f", "arguments": "{}"}},)))
    producer = DefaultProducer({"medium": client}, {"medium": "m"})
    out = producer.produce(_record("bfcl", ground_truth=[[]], initial_config={}), "medium")
    assert out.tool_calls == ({"function": {"name": "f", "arguments": "{}"}},)
    # 非 swebench 不追加约束指令。
    assert client.calls[0][1][-1]["role"] == "user"


def test_default_producer_error_and_exception():
    error_client = _FakeClient(_api_result(status="timeout", raw_output="", error="timed out"))
    producer = DefaultProducer({"weak": error_client}, {"weak": "m"})
    out = producer.produce(_record("swebench", base_commit="a" * 40), "weak")
    assert out.status == "error"
    assert "timed out" in out.error

    class _BoomClient:
        def complete(self, model_id, messages):
            raise ConnectionError("down")

    producer = DefaultProducer({"weak": _BoomClient()}, {"weak": "m"})
    out = producer.produce(_record("swebench", base_commit="a" * 40), "weak")
    assert out.status == "error"
    assert "down" in out.error
