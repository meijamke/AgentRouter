"""M3-⑦ 真实设备轨迹采集 device_trajectory.py 的单测（fake 注入，控制流真测，无网络无真机）。

覆盖：
- StepObservation / DeviceTrajectoryStep schema：to_dict / from_dict 往返一致；
- estimate_tokens：token 估算（接口不回 usage，文档化估算）；
- DeviceTrajectoryStore：JSONL 追加落盘（断点续存）+ load / existing_prefix_ids 去重；
- DeviceTrajectoryCollector.collect_step：复用 score_models + agent 控制流，fake
  channel/executor 注入，验证 step 字段 = 打分/选模型/执行各步真实搬运，observation
  的 success 由 judge 判、端到端时延由 channel 回传，不伪造；
- observe_all：采集全候选档，凑齐 answer_table[prefix][model_id]（每步 3 模型观测）；
- collect_device_trajectories：多步按 instance 分组 + prev_correct 串接 + resume + limit。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import routing_eval
import device_trajectory
from agent import InstanceSelector
from device_env import DEVICE_MODELS, ModelExecutionError, StaticDeviceRegistry
from device_trajectory import (
    DecisionReplay,
    DeviceCollectionSummary,
    DeviceTrajectoryCollector,
    DeviceTrajectoryStep,
    DeviceTrajectoryStore,
    StepObservation,
    build_judge_callback,
    collect_device_trajectories,
    estimate_tokens,
    explain_decision,
    missing_judge_reason,
    observation_from_dict,
    observation_to_dict,
    replay_step,
    replay_to_dict,
    replay_trajectories,
    step_from_dict,
    step_to_dict,
    step_prefix_id,
)
from router import LatencyBudgetViolation, ScoreNet
from scoring_pipeline import ApiResult

WEAK = routing_eval.WEAK_ID
MEDIUM = routing_eval.MEDIUM_ID
STRONG = routing_eval.STRONG_ID
TIERS = [WEAK, MEDIUM, STRONG]


def _record(pid: str, *, instance_id: str = "inst1", step_index: int = 0, benchmark: str = "qmsum") -> dict:
    return {
        "id": pid,
        "instance_id": instance_id,
        "step_index": step_index,
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": f"prefix {pid}"}],
        "total_steps": 2,
    }


def _obs(success=True, latency=42.0, in_tokens=3, out_tokens=2) -> StepObservation:
    return StepObservation(
        success=success,
        end_to_end_latency_ms=latency,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
    )


def _step(instance_id="inst1", step_index=0) -> DeviceTrajectoryStep:
    return DeviceTrajectoryStep(
        instance_id=instance_id,
        step_index=step_index,
        benchmark="qmsum",
        context="user: prefix p1",
        ranked=(STRONG, MEDIUM, WEAK),
        scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
        selected_model_id=STRONG,
        selected_device_id="device-strong",
        is_cloud=False,
        output="real-out",
        observations={STRONG: _obs()},
        total_steps=2,
        collected_at="2026-12-15T00:00:00+00:00",
    )


# ---------------------------------------------------------------- schema 往返


def test_step_prefix_id_format():
    assert step_prefix_id("inst1", 3) == "inst1@3"


def test_observation_to_from_dict_roundtrip():
    obs = _obs(success=True, latency=12.5, in_tokens=7, out_tokens=8)
    assert observation_from_dict(observation_to_dict(obs)) == obs


def test_observation_from_dict_tolerates_missing():
    obs = observation_from_dict({})
    assert obs.success is None
    assert obs.end_to_end_latency_ms == 0.0
    assert obs.input_tokens == 0


def test_step_to_from_dict_roundtrip():
    step = _step()
    restored = step_from_dict(step_to_dict(step))
    assert restored == step


def test_step_to_from_dict_preserves_messages():
    # 原始多轮 messages 随轨迹落盘（m13），供轨迹重训原样恢复训练分布。
    step = DeviceTrajectoryStep(
        instance_id="inst1",
        step_index=0,
        benchmark="qmsum",
        context="user: c",
        ranked=(STRONG,),
        scores={STRONG: 1.0},
        selected_model_id=STRONG,
        selected_device_id="d",
        is_cloud=False,
        output=None,
        messages=(
            {"role": "user", "content": "第一步"},
            {"role": "assistant", "content": "答"},
        ),
        observations={STRONG: _obs()},
    )
    restored = step_from_dict(step_to_dict(step))
    assert restored.messages == step.messages


def test_estimate_tokens():
    assert estimate_tokens(None) == 0
    assert estimate_tokens("") == 0
    assert estimate_tokens("1234") == 1  # 4 字符 → ceil(4/4)=1
    assert estimate_tokens("12345") == 2  # 5 字符 → ceil(5/4)=2
    assert estimate_tokens("四个字符啊") == 2  # 5 字符 → ceil(5/4)=2


# ---------------------------------------------------------------- 落盘 + 断点续存


def test_store_append_flushes_to_jsonl(tmp_path: Path):
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    store.append(_step("inst1", 0))
    store.append(_step("inst2", 0))

    loaded = store.load()
    assert [s.instance_id for s in loaded] == ["inst1", "inst2"]
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["instance_id"] == "inst1"


def test_store_existing_prefix_ids(tmp_path: Path):
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    store.append(_step("inst1", 0))
    store.append(_step("inst1", 1))
    assert store.existing_prefix_ids() == {"inst1@0", "inst1@1"}


def test_store_load_missing_file_is_empty(tmp_path: Path):
    store = DeviceTrajectoryStore(tmp_path / "missing.jsonl")
    assert store.load() == []
    assert store.existing_prefix_ids() == set()


# ---------------------------------------------------------------- 采集点（控制流真测）


def _collector(tmp_path: Path, *, judge=None, observe_all=False):
    """用 fake channel/executor 接线 collector（本地候选充足 → 走 channel，不上云）。"""
    calls: list[tuple[str, str, str]] = []

    class _FakeChannel:
        def call(self, device_id: str, model_id: str, ctx):
            calls.append((device_id, model_id, ctx))
            return ("real-out", 42.0)

    class _FakeExecutor:
        def execute(self, model_id: str, ctx):
            raise AssertionError("本地候选充足，不该上云")

    model = ScoreNet()
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    collector = DeviceTrajectoryCollector(
        model,
        {},
        InstanceSelector(StaticDeviceRegistry()),
        _FakeChannel(),
        _FakeExecutor(),
        store,
        judge=judge,
        observe_all=observe_all,
        candidate_devices={m: d for d, m in DEVICE_MODELS.items()},
    )
    return collector, store, calls


def test_collect_step_records_routed_observation(tmp_path: Path):
    collector, store, calls = _collector(tmp_path, judge=lambda rec, out: out == "real-out")
    step = collector.collect_step(_record("p1"))

    # 身份 + 路由细节来自打分/选模型/执行各步真实搬运。
    assert step.prefix_id == "inst1@0"
    assert step.instance_id == "inst1"
    assert step.step_index == 0
    assert step.benchmark == "qmsum"
    assert set(step.ranked) == set(TIERS)
    assert step.selected_model_id == step.ranked[0]  # 选中模型 = 打分首选
    assert step.selected_device_id is not None
    assert step.is_cloud is False
    assert step.output == "real-out"

    # 观测：success 由 judge 判、端到端时延由 channel 回传，不伪造。
    obs = step.observations[step.selected_model_id]
    assert obs.success is True
    assert obs.end_to_end_latency_ms == 42.0
    assert obs.input_tokens > 0

    # 已落盘且可读回；执行真实走了 channel（本地候选充足）。
    assert store.load() == [step]
    assert len(calls) == 1


def test_collect_step_without_judge_leaves_success_none(tmp_path: Path):
    collector, _, _ = _collector(tmp_path, judge=None)
    step = collector.collect_step(_record("p1"))
    obs = step.observations[step.selected_model_id]
    assert obs.success is None  # 未接 judge → 不伪造 correct
    assert obs.end_to_end_latency_ms == 42.0


def test_collect_step_observe_all_records_all_candidates(tmp_path: Path):
    collector, store, calls = _collector(tmp_path, judge=lambda rec, out: True, observe_all=True)
    step = collector.collect_step(_record("p1"))

    # 选中模型执行 1 次 + 其余 2 档各执行 1 次 = 3 次 channel.call。
    assert set(step.observations) == set(TIERS)
    assert len(calls) == 3
    assert all(o.success is True for o in step.observations.values())


# ---------------------------------------------------------------- 兜底错标回归（C1）

def test_collect_step_backfills_actual_selection_after_failover(tmp_path: Path, monkeypatch):
    """换机兜底：首选设备调用失败 → 换机到次选；记录的选中项 = 实际执行的次选。"""
    monkeypatch.setattr(
        device_trajectory.routing_eval,
        "score_models",
        lambda model, record, skill_profile, prev_correct=None, model_ids=None: (
            [STRONG, MEDIUM, WEAK],
            {STRONG: 0.9, MEDIUM: 0.5, WEAK: 0.1},
        ),
    )
    calls: list[tuple[str, str, str]] = []

    class _FailingStrongChannel:
        def call(self, device_id: str, model_id: str, ctx):
            calls.append((device_id, model_id, ctx))
            if device_id == "device-strong":
                raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")
            return ("medium-out", 9.0)

    class _NoCloud:
        def execute(self, model_id: str, ctx):
            raise AssertionError("换机命中 MEDIUM，不该上云")

    model = ScoreNet()
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    collector = DeviceTrajectoryCollector(
        model, {}, InstanceSelector(StaticDeviceRegistry()), _FailingStrongChannel(),
        _NoCloud(), store, judge=lambda rec, out: out == "medium-out",
    )

    step = collector.collect_step(_record("p1"))

    # 记录的选择 = 实际执行（换机后的 MEDIUM / device-medium），而非首次预选的 STRONG。
    assert step.selected_model_id == MEDIUM
    assert step.selected_device_id == "device-medium"
    assert step.is_cloud is False
    assert step.output == "medium-out"
    assert [d for d, _, _ in calls] == ["device-strong", "device-medium"]
    assert step.observations[MEDIUM].success is True


def test_collect_step_backfills_cloud_selection_when_local_exhausted(tmp_path: Path, monkeypatch):
    """上云兜底：本地候选全部失败 → 上云；记录 is_cloud=True + 选中模型 = router 首选。"""
    monkeypatch.setattr(
        device_trajectory.routing_eval,
        "score_models",
        lambda model, record, skill_profile, prev_correct=None, model_ids=None: (
            [STRONG, MEDIUM, WEAK],
            {STRONG: 0.9, MEDIUM: 0.5, WEAK: 0.1},
        ),
    )

    class _BoomChannel:
        def call(self, device_id: str, model_id: str, ctx):
            raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")

    class _CloudExecutor:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def execute(self, model_id: str, ctx):
            self.calls.append((model_id, ctx))
            return ("cloud-out", 3.0)

    executor = _CloudExecutor()
    model = ScoreNet()
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    collector = DeviceTrajectoryCollector(
        model, {}, InstanceSelector(StaticDeviceRegistry()), _BoomChannel(), executor, store,
        judge=lambda rec, out: out == "cloud-out",
    )

    step = collector.collect_step(_record("p1"))

    assert step.is_cloud is True
    assert step.selected_model_id == STRONG  # 上云执行 router 首选画像
    assert step.selected_device_id is None
    assert step.output == "cloud-out"
    assert step.observations[STRONG].success is True
    assert executor.calls == [(STRONG, routing_eval.assemble_context(_record("p1")))]


# ---------------------------------------------------------------- 多步批量采集


def test_collect_device_trajectories_threads_prev_correct(tmp_path: Path, monkeypatch):
    """多步：同一 instance 内上一步选中模型的 success 作为下一步 prev_correct。"""
    collector, _, _ = _collector(tmp_path, judge=lambda rec, out: int(rec["step_index"]) != 1)
    prev_seen: list[bool | None] = []
    orig = device_trajectory.routing_eval.score_models

    def spy(model, record, skill_profile, prev_correct=None, model_ids=None):
        prev_seen.append(prev_correct)
        return orig(model, record, skill_profile, prev_correct=prev_correct, model_ids=model_ids)

    monkeypatch.setattr(device_trajectory.routing_eval, "score_models", spy)

    records = [
        _record("p1", instance_id="inst1", step_index=0),
        _record("p2", instance_id="inst1", step_index=1),
        _record("p3", instance_id="inst1", step_index=2),
    ]
    # judge: step_index==0 → True；step_index==1 → False；step_index==2 → True。
    collect_device_trajectories(collector, records)

    assert prev_seen == [None, True, False]


def test_collect_device_trajectories_resume_skips_existing(tmp_path: Path):
    collector, store, calls = _collector(tmp_path)
    records = [
        _record("p1", instance_id="inst1", step_index=0),
        _record("p2", instance_id="inst2", step_index=0),
    ]

    summary = collect_device_trajectories(collector, records)
    assert summary.collected == 2
    assert summary.skipped == 0
    assert len(calls) == 2

    # 重跑：已落盘的 2 步全跳过，不再执行（断点续存）。
    summary2 = collect_device_trajectories(collector, records + [_record("p3", instance_id="inst3", step_index=0)])
    assert summary2.collected == 1
    assert summary2.skipped == 2
    assert len(calls) == 3
    assert [s.instance_id for s in store.load()] == ["inst1", "inst2", "inst3"]


def test_collect_device_trajectories_limit_takes_first_n(tmp_path: Path):
    collector, _, calls = _collector(tmp_path)
    records = [_record(f"p{i}", instance_id=f"inst{i}", step_index=0) for i in range(5)]
    summary = collect_device_trajectories(collector, records, limit=2, resume=False)
    assert summary.steps == 2
    assert summary.collected == 2
    assert len(calls) == 2
    assert isinstance(summary, DeviceCollectionSummary)
    assert summary.trajectories_path.endswith("t.jsonl")


def test_collect_device_trajectories_unifies_idless_fallback(tmp_path: Path):
    """:无任何 id 的记录：分组占位与 step.instance_id 同口径（m18），去重不再撞 ``?@step``。"""
    collector, store, _ = _collector(tmp_path)
    recs = [
        {"step_index": 0, "benchmark": "qmsum", "messages": [{"role": "user", "content": "a"}]},
        {"step_index": 1, "benchmark": "qmsum", "messages": [{"role": "user", "content": "b"}]},
    ]
    summary = collect_device_trajectories(collector, recs)
    assert summary.collected == 2
    ids = [s.instance_id for s in store.load()]
    # 分组与落盘一致地使用 __single_{i} 占位，而非一处分组用占位、一处落盘用 "?"。
    assert ids == ["__single_0", "__single_1"]
    prefixes = [s.prefix_id for s in store.load()]
    assert prefixes == ["__single_0@0", "__single_1@1"]


# ---------------------------------------------------------------- judge 接线 + 未接 judge 拒绝


class _FakeJudgeClient:
    """mock judge 模型：按预设 raw_output 回传 ApiResult（只验回调控制流，不伪造验收数据）。"""

    def __init__(self, raw: str = "", status: str = "ok") -> None:
        self.raw = raw
        self.status = status

    def complete(self, model_id, messages):
        return ApiResult(status=self.status, raw_output=self.raw)


def test_build_judge_callback_returns_judge_verdict_correct():
    judge = build_judge_callback(_FakeJudgeClient(raw='{"passed": true}'))
    assert judge(_record("p1"), "answer") is True


def test_build_judge_callback_returns_none_when_unjudgeable():
    judge = build_judge_callback(_FakeJudgeClient(raw="not json"))
    assert judge(_record("p1"), "answer") is None


def test_missing_judge_reason_prompts_when_no_judge():
    reason = missing_judge_reason(None)
    assert reason is not None
    assert "未接 judge" in reason
    assert "build_queries" in reason


def test_missing_judge_reason_none_when_judge_connected():
    assert missing_judge_reason(lambda rec, out: True) is None


def test_main_without_judge_refuses_with_exit_code(capsys):
    assert device_trajectory.main([]) == 1
    assert "未接 judge" in capsys.readouterr().err


def test_main_judge_wiring_reaches_edge_profile_executor(monkeypatch, tmp_path: Path, capsys):
    """⑦b 接线冒烟：--judge + --state 走到真机接线（组网 + EdgeProfileExecutor），不再 ImportError。

    只验接线层：judge 用 fake 密钥（构造 OpenAIApiClient 只读两个 key 字段、不发起网络请求）、
    跳过 TwinRouterBench 数据加载与训练（``--state`` 用临时 ScoreNet state 直通路由模型）。
    接线后 records 为空 → 以提示退出；若 EdgeProfileExecutor 仍从 edge_env 导入会在此 ImportError。
    """
    import config
    import train as train_mod
    import torch

    state_path = tmp_path / "score.pt"
    torch.save(ScoreNet().state_dict(), state_path)

    monkeypatch.setattr(config, "load_secrets", lambda: config.Secrets("k", "k"))
    monkeypatch.setattr(train_mod, "load_answer_table", lambda *a, **k: {})
    monkeypatch.setattr(train_mod, "load_records", lambda *a, **k: {})

    rc = device_trajectory.main(
        [
            "--judge",
            "--limit",
            "1",
            "--state",
            str(state_path),
            "--trajectories-path",
            str(tmp_path / "t.jsonl"),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    # 已越过真机接线段：走到 records 为空提示即证明接线（EdgeProfileExecutor import）成功。
    assert "没有可采集的多步 records" in out


# ---------------------------------------------------------------- observe_candidate / invert（T6）

def test_invert_device_profiles_reverses_mapping():
    mapping = {"device-weak": WEAK, "device-medium": MEDIUM, "device-strong": STRONG}
    assert device_trajectory.invert_device_profiles(mapping) == {
        WEAK: "device-weak",
        MEDIUM: "device-medium",
        STRONG: "device-strong",
    }
    assert device_trajectory.invert_device_profiles({}) == {}


def test_observe_candidate_failure_records_success_none(tmp_path: Path):
    # 非选中候选执行失败/断连 → success=None、时延 0（判定不了，不伪造）。
    collector, _, _ = _collector(tmp_path, judge=lambda rec, out: True)

    class _BoomChannel:
        def call(self, device_id: str, model_id: str, ctx):
            raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")

    collector._channel = _BoomChannel()
    obs = collector._observe_candidate(_record("p1"), "ctx", MEDIUM, "device-medium")

    assert obs.success is None
    assert obs.end_to_end_latency_ms == 0.0
    assert obs.input_tokens == 0  # 失败时 output=None、ctx 未写入 token 估算
    assert obs.output_tokens == 0


# ---------------------------------------------------------------- 决策回放/解释（红线 9）


def test_explain_decision_score_first():
    reason = explain_decision(_step())
    assert "score 首选" in reason
    assert STRONG in reason


def test_explain_decision_failover():
    step = DeviceTrajectoryStep(
        instance_id="inst1",
        step_index=0,
        benchmark="qmsum",
        context="c",
        ranked=(STRONG, MEDIUM, WEAK),
        scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
        selected_model_id=MEDIUM,
        selected_device_id="device-medium",
        is_cloud=False,
        output="o",
        observations={MEDIUM: _obs()},
    )
    reason = explain_decision(step)
    assert "换机兜底" in reason
    assert "第 2 候选" in reason
    assert MEDIUM in reason


def test_explain_decision_cloud_fallback():
    step = DeviceTrajectoryStep(
        instance_id="inst1",
        step_index=0,
        benchmark="qmsum",
        context="c",
        ranked=(STRONG, MEDIUM, WEAK),
        scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
        selected_model_id=STRONG,
        selected_device_id=None,
        is_cloud=True,
        output="o",
        observations={STRONG: _obs()},
    )
    assert "上云兜底" in explain_decision(step)


def test_explain_decision_no_execution():
    step = DeviceTrajectoryStep(
        instance_id="inst1",
        step_index=0,
        benchmark="qmsum",
        context="c",
        ranked=(),
        scores={},
        selected_model_id=None,
        selected_device_id=None,
        is_cloud=False,
        output=None,
    )
    assert "无实际执行" in explain_decision(step)


def test_replay_step_rebuilds_decision_fields():
    step = _step()
    replay = replay_step(step)
    assert isinstance(replay, DecisionReplay)
    assert replay.prefix_id == "inst1@0"
    assert replay.ranked == (STRONG, MEDIUM, WEAK)
    assert replay.scores == step.scores
    assert replay.selected_model_id == STRONG
    assert replay.selected_device_id == "device-strong"
    assert replay.reason == explain_decision(step)


def test_replay_trajectories_reads_jsonl_and_rebuilds(tmp_path: Path):
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    store.append(_step("inst1", 0))
    store.append(_step("inst2", 0))

    replays = replay_trajectories(store.path)
    assert len(replays) == 2
    assert [r.instance_id for r in replays] == ["inst1", "inst2"]
    d = replay_to_dict(replays[0])
    assert d["ranked"] == [STRONG, MEDIUM, WEAK]
    assert d["scores"] == {WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9}
    assert d["selected_model_id"] == STRONG
    assert "reason" in d


def test_replay_trajectories_missing_file_is_empty(tmp_path: Path):
    assert replay_trajectories(tmp_path / "missing.jsonl") == []


def test_main_replay_prints_json_without_judge(tmp_path: Path, capsys):
    store = DeviceTrajectoryStore(tmp_path / "t.jsonl")
    store.append(_step("inst1", 0))
    rc = device_trajectory.main(
        ["--replay", "--trajectories-path", str(store.path)]
    )
    out = capsys.readouterr().out
    assert rc == 0
    parsed = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
    assert len(parsed) == 1
    assert parsed[0]["ranked"] == [STRONG, MEDIUM, WEAK]
    assert "reason" in parsed[0]


# ---------------------------------------------------------------- 端侧时延预算（红线 10）


def test_collect_step_rejects_over_budget_forward(tmp_path: Path, monkeypatch):
    """端侧 score 前向超预算且 policy=reject → collect_step 抛 LatencyBudgetViolation（不执行）。"""
    ticks = iter([0.0, 2.0])  # start=0, end=2s → 2000ms > 1ms 预算
    monkeypatch.setattr(
        device_trajectory.routing_eval.router.time, "perf_counter", lambda: next(ticks)
    )

    class _Chan:
        def call(self, device_id, model_id, ctx):
            raise AssertionError("reject 应在执行前抛，不该走到 channel")

    class _Exec:
        def execute(self, model_id, ctx):
            raise AssertionError("reject 应在执行前抛，不该走到 executor")

    collector = DeviceTrajectoryCollector(
        ScoreNet(),
        {},
        InstanceSelector(StaticDeviceRegistry()),
        _Chan(),
        _Exec(),
        DeviceTrajectoryStore(tmp_path / "t.jsonl"),
        judge=lambda rec, out: True,
        forward_budget_ms=1.0,
        forward_budget_policy="reject",
    )
    with pytest.raises(LatencyBudgetViolation):
        collector.collect_step(_record("p1"))


def test_collect_step_budget_off_by_default_no_timing(tmp_path: Path, monkeypatch):
    """默认 forward_budget_ms=None：collect_step 不测时、不拦截（行为与旧版一致）。"""
    monkeypatch.setattr(
        device_trajectory.routing_eval.router.time,
        "perf_counter",
        lambda: (_ for _ in ()).throw(AssertionError("预算关闭时不该计时")),
    )
    collector, store, calls = _collector(tmp_path, judge=lambda rec, out: True)
    step = collector.collect_step(_record("p1"))
    assert step.selected_model_id == step.ranked[0]
    assert len(calls) == 1
