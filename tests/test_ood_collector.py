"""M3-⑨ ood_collector.py 的采数 collector 骨架单测（合成数据，无网络无密钥无设备）。

覆盖：
- 控制流「读 edge_executable + 三基线（路由/全用最强/三档候选）+ judge」；
- 每行合法 OodRunRecord（可被 ood_eval.load_run_records 读回 + 出指标）；
- 诚实红线：执行失败 / judge 失败 / edge_executable 无法判定 → 如实写 null / 跳过；
- 幂等续跑、输入读取（records / ⑧ 报告 edge_executable_by_record）、默认判分。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ood_collector
import ood_eval
from ood_collector import (
    CollectSummary,
    RouteDecision,
    RunResult,
    RunTarget,
    cloud_target,
    collect_records,
    default_judge,
    edge_target,
    fake_execute,
    fake_judge,
    fake_route,
    load_executable_map,
    load_records,
    record_to_dict,
    write_run_records,
)


# ---------------------------------------------------------------- 合成记录 / 注入 fake

def _record(rid: str = "r0", benchmark: str = "swebench", **extra) -> dict:
    rec = {"id": rid, "benchmark": benchmark, "messages": [{"role": "user", "content": "hi"}]}
    rec.update(extra)
    return rec


class RecordingExecute:
    """记录每次执行的目标并按序返回 ok 结果。"""

    def __init__(self, latency: float | None = 10.0) -> None:
        self.targets: list[RunTarget] = []
        self.latency = latency

    def __call__(self, record, target: RunTarget) -> RunResult:
        self.targets.append(target)
        return RunResult(
            status="ok",
            raw_output=f"out:{target.kind}:{target.tier or ''}",
            latency_ms=self.latency,
        )


class QueueJudge:
    """按调用顺序弹出固定 outcome 序列。"""

    def __init__(self, outcomes: list[bool | None]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, record, result: RunResult) -> bool | None:
        self.calls += 1
        return self.outcomes.pop(0)


class FixedRoute:
    def __init__(self, decision: RouteDecision) -> None:
        self.decision = decision
        self.calls: list[tuple[dict, bool]] = []

    def __call__(self, record, edge_executable: bool) -> RouteDecision:
        self.calls.append((dict(record), edge_executable))
        return self.decision


# ---------------------------------------------------------------- 控制流

def test_collect_runs_three_baselines_control_flow():
    record = _record("r0", "swebench")
    route = FixedRoute(RouteDecision(to_cloud=False, tier="medium"))
    execute = RecordingExecute()
    judge = QueueJudge([True, False, None, True, False])

    summary = collect_records(
        [record], {"r0": True}, route=route, execute=execute, judge=judge
    )

    # 路由只读一次 edge_executable=True。
    assert route.calls == [(record, True)]
    # 执行顺序：路由(edge medium) → 全用最强(edge strong) → 三档候选(weak/medium/strong)。
    assert execute.targets == [
        edge_target("medium"),
        edge_target("strong"),
        edge_target("weak"),
        edge_target("medium"),
        edge_target("strong"),
    ]
    assert judge.calls == 5

    assert summary.total == 1 and summary.collected == 1
    rec = summary.records[0]
    assert rec.record_id == "r0" and rec.benchmark == "swebench"
    assert rec.edge_executable is True
    assert rec.routed_to_cloud is False
    assert rec.routed_outcome is True
    assert rec.strong_outcome is False
    assert rec.candidate_outcomes == {"weak": None, "medium": True, "strong": False}
    assert rec.routed_latency_ms == 10.0 and rec.strong_latency_ms == 10.0


def test_collect_routed_to_cloud_and_strong_cloud_fallback():
    # 端侧不可执行：路由应正确上云；全用最强基线也自然上云兜底。
    record = _record("r0", "bfcl")
    route = FixedRoute(RouteDecision(to_cloud=True))
    execute = RecordingExecute()
    judge = QueueJudge([True, True, None, None, None])  # 三档候选端侧全失败（judge 判不了）

    summary = collect_records(
        [record], {"r0": False}, route=route, execute=execute, judge=judge
    )

    rec = summary.records[0]
    assert rec.routed_to_cloud is True
    assert rec.routed_outcome is True
    assert rec.strong_outcome is True
    assert rec.candidate_outcomes == {"weak": None, "medium": None, "strong": None}
    # 路由目标与全用最强目标都是云。
    assert execute.targets[0] == cloud_target()
    assert execute.targets[1] == cloud_target()
    assert execute.targets[2:] == [
        edge_target("weak"),
        edge_target("medium"),
        edge_target("strong"),
    ]


def test_collect_route_accepts_plain_bool():
    # route 返回裸 bool 也接受（True=上云）。
    record = _record("r0", "swebench")
    summary = collect_records(
        [record], {"r0": True}, route=lambda r, e: True,
        execute=RecordingExecute(), judge=QueueJudge([True, True, True, True, True]),
    )
    assert summary.records[0].routed_to_cloud is True


# ---------------------------------------------------------------- 诚实红线：如实 null / 跳过

def test_collect_skips_undetermined_edge_executable():
    summary = collect_records(
        [_record("r0")], {"r0": None},
        route=FixedRoute(RouteDecision(to_cloud=True)),
        execute=RecordingExecute(), judge=QueueJudge([]),
    )
    assert summary.collected == 0
    assert summary.skipped_undetermined == 1
    assert summary.records == []


def test_collect_skips_missing_edge_executable_key():
    summary = collect_records(
        [_record("r0")], {},
        route=FixedRoute(RouteDecision(to_cloud=True)),
        execute=RecordingExecute(), judge=QueueJudge([]),
    )
    assert summary.skipped_undetermined == 1 and summary.records == []


def test_collect_errored_on_route_exception_and_invalid_benchmark():
    def boom(record, edge_executable):
        raise RuntimeError("router down")

    # 路由异常 → errored。
    s1 = collect_records([_record("r0")], {"r0": True}, route=boom,
                         execute=RecordingExecute(), judge=QueueJudge([]))
    assert s1.errored == 1 and s1.records == []

    # 缺 benchmark → errored。
    s2 = collect_records([_record("r1", benchmark="")], {"r1": True},
                         route=FixedRoute(RouteDecision(to_cloud=True)),
                         execute=RecordingExecute(), judge=QueueJudge([]))
    assert s2.errored == 1 and s2.records == []


def test_collect_execute_failure_writes_null_not_false():
    class FailingExecute:
        def __call__(self, record, target):
            return RunResult(status="error", error="端点超时")

    summary = collect_records(
        [_record("r0")], {"r0": True},
        route=FixedRoute(RouteDecision(to_cloud=False, tier="strong")),
        execute=FailingExecute(), judge=QueueJudge([]),
    )
    rec = summary.records[0]
    assert summary.collected == 1
    assert rec.routed_outcome is None
    assert rec.strong_outcome is None
    assert rec.candidate_outcomes == {"weak": None, "medium": None, "strong": None}


def test_collect_execute_and_judge_exceptions_write_null():
    def raising_execute(record, target):
        raise ConnectionError("device unreachable")

    def raising_judge(record, result):
        raise RuntimeError("judge blew up")

    s_exec = collect_records(
        [_record("r0")], {"r0": True},
        route=FixedRoute(RouteDecision(to_cloud=True)),
        execute=raising_execute, judge=QueueJudge([]),
    )
    assert s_exec.records[0].routed_outcome is None

    s_judge = collect_records(
        [_record("r0")], {"r0": True},
        route=FixedRoute(RouteDecision(to_cloud=True)),
        execute=RecordingExecute(), judge=raising_judge,
    )
    assert s_judge.records[0].routed_outcome is None


def test_collect_sanitizes_bad_latency_to_none():
    class BadLatencyExecute:
        def __call__(self, record, target):
            return RunResult(status="ok", raw_output="x", latency_ms=-5.0)

    summary = collect_records(
        [_record("r0")], {"r0": True},
        route=FixedRoute(RouteDecision(to_cloud=True)),
        execute=BadLatencyExecute(),
        judge=QueueJudge([True, True, True, True, True]),
    )
    rec = summary.records[0]
    assert rec.routed_latency_ms is None and rec.strong_latency_ms is None


# ---------------------------------------------------------------- 序列化 / 读回（ood_eval 兼容）

def _sample_records() -> list[ood_eval.OodRunRecord]:
    return [
        ood_eval.OodRunRecord(
            record_id="r0", benchmark="swebench", edge_executable=True,
            routed_to_cloud=False, routed_outcome=True, strong_outcome=True,
            candidate_outcomes={"weak": False, "medium": True, "strong": True},
            routed_latency_ms=1150.0, strong_latency_ms=880.0,
        ),
        ood_eval.OodRunRecord(
            record_id="r1", benchmark="bfcl", edge_executable=False,
            routed_to_cloud=True, routed_outcome=True, strong_outcome=False,
            candidate_outcomes={"weak": None, "medium": None, "strong": None},
        ),
    ]


def test_write_and_read_back_roundtrip(tmp_path: Path):
    out = tmp_path / "ood_runs.jsonl"
    write_run_records(_sample_records(), out)

    # ood_eval --runs 能读回并出指标（roundtrip）。
    loaded = ood_eval.load_run_records(out)
    assert [r.record_id for r in loaded] == ["r0", "r1"]
    assert loaded[0].candidate_outcomes == {"weak": False, "medium": True, "strong": True}
    assert loaded[1].candidate_outcomes == {"weak": None, "medium": None, "strong": None}
    metrics = ood_eval.compute_ood_metrics(loaded)
    assert metrics.n_records == 2


def test_write_run_records_resume_is_idempotent(tmp_path: Path):
    out = tmp_path / "ood_runs.jsonl"
    assert write_run_records(_sample_records(), out) == 2
    # 再次写入相同 record_id → 全部跳过（幂等续跑）。
    assert write_run_records(_sample_records(), out) == 0
    assert write_run_records(_sample_records(), out, resume=False) == 2  # 不续跑则重写


def test_record_to_dict_has_eight_core_fields():
    d = record_to_dict(_sample_records()[0])
    assert set(d) == {
        "record_id", "benchmark", "edge_executable", "routed_to_cloud",
        "routed_outcome", "strong_outcome", "candidate_outcomes",
        "routed_latency_ms", "strong_latency_ms",
    }
    # 能被 normalize_record 校验通过（合法 OodRunRecord 行）。
    assert ood_eval.normalize_record(d).record_id == "r0"


# ---------------------------------------------------------------- 输入读取

def test_load_records_and_executable_map(tmp_path: Path):
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(_record(f"r{i}")) for i in range(2)) + "\n", encoding="utf-8"
    )
    assert [r["id"] for r in load_records(records_path)] == ["r0", "r1"]
    with pytest.raises(FileNotFoundError):
        load_records(tmp_path / "missing.jsonl")

    # ⑧ 报告完整 JSON 形态。
    report = tmp_path / "edge_report.json"
    report.write_text(
        json.dumps({"tier_summaries": {}, "edge_executable_by_record": {"r0": True, "r1": None}}),
        encoding="utf-8",
    )
    assert load_executable_map(report) == {"r0": True, "r1": None}

    # 纯 {record_id: bool|null} 形态。
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"r0": False}), encoding="utf-8")
    assert load_executable_map(plain) == {"r0": False}

    # 非法值抛错。
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"r0": "yes"}), encoding="utf-8")
    with pytest.raises(ValueError, match="bool 或 null"):
        load_executable_map(bad)


# ---------------------------------------------------------------- 默认判分

def test_default_judge_gsm8k_deterministic():
    rec = _record("g0", benchmark=ood_eval.GSM8K_BENCHMARK, reference_answer="#### 16")
    assert default_judge(rec, RunResult(status="ok", raw_output="the answer is 16")) is True
    assert default_judge(rec, RunResult(status="ok", raw_output="result 15")) is False
    # 执行失败 → 判不了。
    assert default_judge(rec, RunResult(status="error", error="x")) is None


def test_default_judge_execution_returns_none_without_materialized_data():
    # swebench 记录缺 base_commit → execution_agent 判不了（correct=None），不伪造。
    rec = _record("s0", benchmark="swebench")
    assert default_judge(rec, RunResult(status="ok", raw_output="diff --git a/x b/x")) is None


# ---------------------------------------------------------------- fake（控制流验证）

def test_fake_route_branches_on_edge_executable():
    assert fake_route(_record(), True) == RouteDecision(to_cloud=False, tier="strong")
    assert fake_route(_record(), False) == RouteDecision(to_cloud=True)


def test_fake_execute_and_judge_are_deterministic():
    r1 = fake_execute(_record("a"), edge_target("weak"))
    r2 = fake_execute(_record("a"), edge_target("weak"))
    assert r1.raw_output == r2.raw_output
    assert fake_judge(_record("a"), r1) == fake_judge(_record("a"), r2)
    assert isinstance(fake_judge(_record("a"), r1), bool)


def test_fake_cli_writes_readable_runs(tmp_path: Path):
    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(_record(f"r{i}")) for i in range(3)) + "\n", encoding="utf-8"
    )
    exec_path = tmp_path / "edge_report.json"
    exec_path.write_text(
        json.dumps({"edge_executable_by_record": {"r0": True, "r1": False, "r2": None}}),
        encoding="utf-8",
    )
    out = tmp_path / "ood_runs.jsonl"

    rc = ood_collector._main([
        "--records", str(records_path),
        "--executable", str(exec_path),
        "--out", str(out),
        "--fake",
    ])
    assert rc == 0
    # r2 的 edge_executable=None → 跳过，产出 r0/r1 两行。
    loaded = ood_eval.load_run_records(out)
    assert [r.record_id for r in loaded] == ["r0", "r1"]
    assert ood_eval.compute_ood_metrics(loaded).n_records == 2
