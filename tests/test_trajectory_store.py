"""M2 轨迹采集管道 trajectory_store.py 的单测（fake 注入，控制流真测，无网络无密钥）。

覆盖：
- Trajectory schema：to_dict / from_dict 往返一致，result 暂记原始输出；
- TrajectoryStore：追加落盘（断点续存）+ load / existing_query_ids 去重；
- 上报抽象：NoopReporter + 注入 fake reporter 验证批量上报条数与批次节奏；
- TrajectoryCollector / collect_trajectories：复用 routing_eval.run_route 控制流，
  fake channel/executor 注入，验证轨迹字段 = 打分/选模型/执行各步真实搬运；
- resume：已落盘 query 跳过，不重复执行。
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

import routing_eval
import trajectory_store
from trajectory_store import (
    CollectionSummary,
    NoopReporter,
    Trajectory,
    TrajectoryCollector,
    TrajectoryStore,
    collect_trajectories,
    default_redactor,
    default_retention_days,
    trajectory_from_dict,
    trajectory_to_dict,
)
from agent import InstanceSelector
from device_env import StaticDeviceRegistry
from router import ScoreNet

WEAK = routing_eval.WEAK_ID
MEDIUM = routing_eval.MEDIUM_ID
STRONG = routing_eval.STRONG_ID
TIERS = [WEAK, MEDIUM, STRONG]


def _record(pid: str, benchmark: str = "qmsum") -> dict:
    return {
        "id": pid,
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": f"prefix {pid}"}],
        "step_index": 1,
        "total_steps": 1,
    }


def _trajectory(query_id: str = "p1", output: str = "raw-out") -> Trajectory:
    return Trajectory(
        query_id=query_id,
        context="user: prefix p1",
        ranked=(WEAK, MEDIUM, STRONG),
        scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
        selected_model_id=STRONG,
        selected_device_id="device-strong",
        is_cloud=False,
        output=output,
        latency_ms=42.0,
        result=output,
        collected_at="2026-12-08T00:00:00+00:00",
    )


# ---------------------------------------------------------------- schema 往返


def test_trajectory_to_from_dict_roundtrip():
    traj = _trajectory()
    restored = trajectory_from_dict(trajectory_to_dict(traj))
    assert restored == traj


def test_trajectory_result_defaults_to_raw_output():
    # 「结果」暂只记原始输出：result == output；correct 预留为 None（M2-②③ 再标）。
    traj = _trajectory(output="hello")
    assert traj.result == "hello" == traj.output
    assert traj.correct is None


def test_trajectory_from_dict_tolerates_missing_fields():
    restored = trajectory_from_dict({"query_id": "p", "ranked": [], "scores": {"m": "0.5"}})
    assert restored.query_id == "p"
    assert restored.context == ""
    assert restored.scores == {"m": 0.5}
    assert restored.selected_model_id is None
    assert restored.correct is None


# ---------------------------------------------------------------- 落盘 + 断点续存


def test_store_append_flushes_to_jsonl(tmp_path: Path):
    path = tmp_path / "trajectories.jsonl"
    store = TrajectoryStore(path)
    store.append(_trajectory("p1"))
    store.append(_trajectory("p2"))

    loaded = store.load()
    assert [t.query_id for t in loaded] == ["p1", "p2"]
    assert loaded[0] == _trajectory("p1")

    # 文件内容是一行一条合法 JSON。
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["query_id"] == "p1"


def test_store_existing_query_ids_dedupes(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "t.jsonl")
    store.append(_trajectory("p1"))
    store.append(_trajectory("p2"))
    assert store.existing_query_ids() == {"p1", "p2"}


def test_store_load_missing_file_is_empty(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "missing.jsonl")
    assert store.load() == []
    assert store.existing_query_ids() == set()


# ---------------------------------------------------------------- 上报接口


def test_noop_reporter_counts():
    assert NoopReporter().report([_trajectory("p1"), _trajectory("p2")]) == 2


def test_store_flush_reports_batch_then_clears(tmp_path: Path):
    calls: list[list[Trajectory]] = []

    class _FakeReporter:
        def report(self, trajectories):
            calls.append(list(trajectories))
            return len(trajectories)

    store = TrajectoryStore(tmp_path / "t.jsonl", reporter=_FakeReporter())
    store.append(_trajectory("p1"))
    store.append(_trajectory("p2"))

    assert store.flush() == 2
    assert [t.query_id for t in calls[0]] == ["p1", "p2"]
    # flush 清空后再次 flush 不重复上报。
    assert store.flush() == 0
    assert len(calls) == 1


# ---------------------------------------------------------------- 采集点（控制流真测）


def _collector(tmp_path: Path, *, channel_output=("real-out", 42.0)):
    """用 fake channel/executor 接线 collector（本地候选充足 → 走 channel，不上云）。"""
    calls: list[tuple[str, str, str]] = []

    class _FakeChannel:
        def call(self, device_id: str, model_id: str, ctx):
            calls.append((device_id, model_id, ctx))
            return channel_output

    class _FakeExecutor:
        def execute(self, model_id: str, ctx):
            raise AssertionError("本地候选充足，不该上云")

    model = ScoreNet()
    store = TrajectoryStore(tmp_path / "t.jsonl")
    collector = TrajectoryCollector(
        model, {}, InstanceSelector(StaticDeviceRegistry()), _FakeChannel(), _FakeExecutor(), store
    )
    return collector, store, calls


def test_collect_builds_trajectory_from_pipeline(tmp_path: Path):
    collector, store, calls = _collector(tmp_path)
    record = _record("p1")

    traj = collector.collect(record)

    # 轨迹五字段 + 路由细节来自 run_route 各步真实搬运。
    assert traj.query_id == "p1"
    assert traj.context == routing_eval.assemble_context(record)
    assert set(traj.ranked) == set(TIERS)
    assert set(traj.scores) == set(TIERS)
    assert traj.selected_model_id in TIERS
    assert traj.selected_model_id == traj.ranked[0]  # 选中模型 = 打分首选
    assert traj.selected_device_id is not None
    assert traj.is_cloud is False
    assert traj.output == "real-out"
    assert traj.latency_ms == 42.0
    assert traj.result == "real-out"

    # 已落盘且可读回。
    assert store.load() == [traj]
    # 执行真实走了 M1 流水线：channel 用它自己的 device_id/model_id 调。
    assert len(calls) == 1
    assert calls[0][1] == traj.selected_model_id


def test_collect_records_scores_per_tier(tmp_path: Path):
    collector, _, _ = _collector(tmp_path)
    traj = collector.collect(_record("p1"))
    # 每档都有 score（打分步骤），且排序与 score 降序一致。
    assert len(traj.scores) == 3
    ranked_scores = [traj.scores[m] for m in traj.ranked]
    assert ranked_scores == sorted(ranked_scores, reverse=True)


def test_collect_trajectories_resume_skips_existing(tmp_path: Path):
    collector, store, calls = _collector(tmp_path)
    records = [_record(f"p{i}") for i in range(3)]

    summary = collect_trajectories(collector, records)
    assert summary.collected == 3
    assert summary.skipped == 0
    assert len(calls) == 3

    # 重跑：已落盘的 3 条全跳过，不再执行（断点续存，不重复跑真实 API）。
    summary2 = collect_trajectories(collector, records + [_record("p3")])
    assert summary2.collected == 1
    assert summary2.skipped == 3
    assert len(calls) == 4  # 只新增 p3 一次执行
    assert [t.query_id for t in store.load()] == ["p0", "p1", "p2", "p3"]


def test_collect_trajectories_limit_takes_first_n(tmp_path: Path):
    collector, _, calls = _collector(tmp_path)
    records = [_record(f"p{i}") for i in range(5)]
    summary = collect_trajectories(collector, records, limit=2, resume=False)
    assert summary.prefixes == 2
    assert summary.collected == 2
    assert len(calls) == 2


def test_collect_trajectories_flushes_in_batches(tmp_path: Path):
    reported_batches: list[list[str]] = []

    class _FakeReporter:
        def report(self, trajectories):
            reported_batches.append([t.query_id for t in trajectories])
            return len(trajectories)

    model = ScoreNet()

    class _FakeChannel:
        def call(self, device_id, model_id, ctx):
            return ("out", 1.0)

    class _FakeExecutor:
        def execute(self, model_id, ctx):
            raise AssertionError("不上云")

    store = TrajectoryStore(tmp_path / "t.jsonl", reporter=_FakeReporter())
    collector = TrajectoryCollector(
        model, {}, InstanceSelector(StaticDeviceRegistry()), _FakeChannel(), _FakeExecutor(), store
    )
    records = [_record(f"p{i}") for i in range(5)]
    summary = collect_trajectories(collector, records, batch_size=2)

    assert summary.collected == 5
    assert summary.reported == 5
    # 每 2 条 flush 一次 + 最后 1 条收尾 flush。
    assert reported_batches == [["p0", "p1"], ["p2", "p3"], ["p4"]]


def test_collect_summary_dataclass_fields(tmp_path: Path):
    collector, _, _ = _collector(tmp_path)
    summary = collect_trajectories(collector, [_record("p1")])
    assert isinstance(summary, CollectionSummary)
    assert summary.prefixes == 1
    assert summary.collected == 1
    assert summary.trajectories_path.endswith("t.jsonl")


# ---------------------------------------------------------------- 坏行容错 + 部分上报（T9）

def test_store_load_skips_half_written_trailing_line(tmp_path: Path):
    # 进程写一行写到一半被 kill 留下的半写行：读入不崩，已落盘轨迹保留 → 断点续存不失效。
    path = tmp_path / "trajectories.jsonl"
    good = json.dumps(trajectory_to_dict(_trajectory("p1")), ensure_ascii=False)
    path.write_text(good + "\n" + '{"query_id": "p2", "cont', encoding="utf-8")

    store = TrajectoryStore(path)
    loaded = store.load()
    assert [t.query_id for t in loaded] == ["p1"]


def test_store_flush_keeps_unreported_pending_on_partial_report(tmp_path: Path):
    # reporter 部分上报（返回条数 < 待报条数）：未上报的保留待下次 flush 重试，不静默丢弃。
    batches: list[list[str]] = []

    class _PartialReporter:
        def report(self, trajectories):
            batches.append([t.query_id for t in trajectories])
            # 每次只成功上报前 1 条。
            return 1

    store = TrajectoryStore(tmp_path / "t.jsonl", reporter=_PartialReporter())
    store.append(_trajectory("p1"))
    store.append(_trajectory("p2"))

    assert store.flush() == 1
    assert batches == [["p1", "p2"]]
    # p1 已上报、被清掉；p2 未上报、保留。
    assert [t.query_id for t in store._pending] == ["p2"]

    # 再次 flush：p2 重试上报。
    assert store.flush() == 1
    assert batches == [["p1", "p2"], ["p2"]]
    assert store._pending == []
# ---------------------------------------------------------------- 隐私（守弱红线 6）


def test_default_redactor_masks_sensitive_forms():
    assert default_redactor("联系 alice@example.com，卡 4111 1111 1111 1111") == "联系 [email]，卡 [number]"
    assert default_redactor("sk-abcdef123456") == "[secret]"
    assert default_redactor("Authorization: Bearer xyz12345678") == "Authorization: [secret]"
    assert default_redactor("api_key=abc123def") == "[secret]"
    assert default_redactor("call 138-0000-1234") == "call [number]"


def test_default_redactor_leaves_plain_text_and_is_idempotent():
    # 普通文本/短数字（步数、延迟）不被误掩码；空串原样。
    assert default_redactor("user: prefix p1") == "user: prefix p1"
    assert default_redactor("step 3 of 10") == "step 3 of 10"
    assert default_redactor("latency 42.0 ms") == "latency 42.0 ms"
    assert default_redactor("") == ""
    text = "alice@example.com 4111 1111 1111 1111"
    assert default_redactor(default_redactor(text)) == default_redactor(text)


def test_store_default_redacts_sensitive_content_on_disk(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "t.jsonl")
    store.append(replace(_trajectory("p1"), context="mail alice@example.com"))
    raw = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "alice@example.com" not in raw
    assert "[email]" in raw


def test_store_injectable_redactor_applies_to_context_output_result(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "t.jsonl", redactor=lambda s: s.replace("secret", "[MASK]"))
    traj = replace(
        _trajectory("p1"),
        context="user says secret-context",
        output="secret-answer",
        result="secret-answer",
    )
    store.append(traj)

    raw = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    assert "secret" not in raw
    loaded = store.load()
    assert loaded[0].context == "user says [MASK]-context"
    assert loaded[0].output == "[MASK]-answer"
    assert loaded[0].result == "[MASK]-answer"


def test_store_redactor_none_writes_raw(tmp_path: Path):
    # 显式传 None：仅限已取得明确同意、轨迹不出本机的部署（文档已声明）。
    store = TrajectoryStore(tmp_path / "t.jsonl", redactor=None)
    store.append(_trajectory("p1", output="mail alice@example.com"))
    assert "alice@example.com" in (tmp_path / "t.jsonl").read_text(encoding="utf-8")


def test_store_reports_redacted_trajectories(tmp_path: Path):
    seen: list[list[tuple[str, str]]] = []

    class _R:
        def report(self, trajectories):
            seen.append([(t.context, t.output) for t in trajectories])
            return len(trajectories)

    store = TrajectoryStore(tmp_path / "t.jsonl", reporter=_R(), redactor=lambda s: s.replace("secret", "X"))
    store.append(replace(_trajectory("p1"), context="secret-ctx", output="secret-out", result="secret-out"))
    assert store.flush() == 1
    assert seen == [[("X-ctx", "X-out")]]


def test_store_prune_expired_removes_old_keeps_new_and_undated(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "t.jsonl", retention_days=30)
    store.append(replace(_trajectory("old"), collected_at="2020-01-01T00:00:00+00:00"))
    store.append(replace(_trajectory("new"), collected_at="2026-12-01T00:00:00+00:00"))
    store.append(replace(_trajectory("undated"), collected_at=""))

    removed = store.prune_expired(now=datetime(2026, 12, 17, tzinfo=timezone.utc))
    assert removed == 1
    assert [t.query_id for t in store.load()] == ["new", "undated"]


def test_store_prune_expired_disabled_when_retention_zero(tmp_path: Path):
    store = TrajectoryStore(tmp_path / "t.jsonl", retention_days=0)
    store.append(_trajectory("old"))
    assert store.prune_expired() == 0
    assert [t.query_id for t in store.load()] == ["old"]


def test_store_prune_expired_keeps_corrupt_lines(tmp_path: Path):
    path = tmp_path / "t.jsonl"
    store = TrajectoryStore(path, retention_days=30)
    store.append(replace(_trajectory("old"), collected_at="2020-01-01T00:00:00+00:00"))
    with path.open("a", encoding="utf-8") as f:
        f.write("{not valid json}\n")
    assert store.prune_expired(now=datetime(2026, 12, 17, tzinfo=timezone.utc)) == 1
    assert "{not valid json}" in path.read_text(encoding="utf-8")


def test_store_rejects_negative_retention(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError):
        TrajectoryStore(tmp_path / "t.jsonl", retention_days=-1)


def test_default_retention_days_env_override(monkeypatch):
    monkeypatch.delenv("AGENTROUTER_TRAJECTORY_RETENTION_DAYS", raising=False)
    assert default_retention_days() == 30
    monkeypatch.setenv("AGENTROUTER_TRAJECTORY_RETENTION_DAYS", "0")
    assert default_retention_days() == 0
    monkeypatch.setenv("AGENTROUTER_TRAJECTORY_RETENTION_DAYS", "90")
    assert default_retention_days() == 90
    monkeypatch.setenv("AGENTROUTER_TRAJECTORY_RETENTION_DAYS", "abc")
    assert default_retention_days() == 30
