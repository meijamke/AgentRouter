"""工单⑦ routing_eval.py 的端到端路由 + §9 指标单测（合成数据，无网络无密钥）。

覆盖：
- ``assemble_context``：messages → 单条文本上下文；
- ``route_features`` / ``rank_models``：17 维特征（含 λ）+ score 降序；
- ``route_models`` / ``run_route``：打分 → 实例选择（→ 执行）控制流，选中模型 = 首选；
- ``differentiation_rate`` / ``per_model_correct_rates``：分化占比 + 各模型正确率；
- ``evaluate_routed_vs_strong`` / ``evaluate_routing_seed``：路由 vs 强基线的正确率对比。
"""

from __future__ import annotations

import math

import pytest
import torch

import routing_eval
from agent import InstanceSelector
from answer_table import AnswerEntry
from device_env import DEVICE_MODELS, ModelExecutionError, StaticDeviceRegistry
from router import INPUT_DIM, LatencyBudgetViolation, ScoreNet
from train import Query

WEAK = routing_eval.WEAK_ID
MEDIUM = routing_eval.MEDIUM_ID
STRONG = routing_eval.STRONG_ID
TIERS = [WEAK, MEDIUM, STRONG]


def _entry(correct, it=100, ot=50) -> AnswerEntry:
    return AnswerEntry(correct=correct, input_tokens=it, output_tokens=ot)


def _record(pid: str, benchmark: str = "qmsum") -> dict:
    return {
        "id": pid,
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": f"prefix {pid}"}],
        "step_index": 1,
        "total_steps": 1,
    }


# ---------------------------------------------------------------- 上下文组装


def test_assemble_context_joins_messages():
    record = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
    }
    assert routing_eval.assemble_context(record) == "system: sys\nuser: hi"


def test_assemble_context_flattens_multimodal_and_skips_empty():
    record = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": ""},
        ]
    }
    assert routing_eval.assemble_context(record) == "user: ab"


# ---------------------------------------------------------------- 特征 + 排序


def test_route_features_dim_is_input_dim():
    feats = routing_eval.route_features(_record("p"), TIERS, {})
    for model_id, vec in feats.items():
        assert len(vec) == INPUT_DIM  # context(8) + profile(8) + λ(1) = 17
        assert vec[-1] == 1.0  # 默认 λ=1


def test_rank_models_returns_all_tiers_in_score_order():
    model = ScoreNet()
    ranked = routing_eval.rank_models(model, _record("p"), {})
    assert sorted(ranked) == sorted(TIERS)
    assert len(ranked) == 3


def test_rank_models_respects_model_ids_subset():
    model = ScoreNet()
    ranked = routing_eval.rank_models(model, _record("p"), {}, model_ids=[MEDIUM, WEAK])
    assert ranked == [MEDIUM, WEAK] or ranked == [WEAK, MEDIUM]
    assert set(ranked) == {MEDIUM, WEAK}


# ---------------------------------------------------------------- 路由控制流


def test_route_models_selected_is_top_ranked():
    model = ScoreNet()
    selector = InstanceSelector(StaticDeviceRegistry())
    result = routing_eval.route_models(model, _record("p"), {}, selector)

    assert result.selected_model_id == result.ranked[0]
    assert result.is_cloud is False
    assert result.output is None
    assert result.latency_ms is None


def test_run_route_executes_via_channel_and_returns_output():
    model = ScoreNet()
    selector = InstanceSelector(StaticDeviceRegistry())

    calls: list[tuple[str, str, str]] = []

    class _FakeChannel:
        def call(self, device_id: str, model_id: str, ctx):
            calls.append((device_id, model_id, ctx))
            return ("real-out", 42.0)

    class _FakeExecutor:
        def execute(self, model_id: str, ctx):
            raise AssertionError("本地候选充足，不该上云")

    record = _record("p")
    result = routing_eval.run_route(
        model, record, {}, selector, _FakeChannel(), _FakeExecutor()
    )

    assert result.output == "real-out"
    assert result.latency_ms == 42.0
    assert result.selected_model_id == result.ranked[0]
    # 选中的设备应与选中模型 1:1 映射（M1 设备退化：device-<tier> → model:...）。
    expected_device = next(
        d for d, m in DEVICE_MODELS.items() if m == result.selected_model_id
    )
    assert calls == [(expected_device, result.selected_model_id, routing_eval.assemble_context(record))]


# ---------------------------------------------------------------- 兜底错标回归（M4）

def test_run_route_reports_actual_selection_after_failover(monkeypatch):
    """换机兜底：首选设备调用失败 → 换机到次选；报告的选中项 = 实际执行的次选。"""
    model = ScoreNet()
    selector = InstanceSelector(StaticDeviceRegistry())
    monkeypatch.setattr(
        routing_eval,
        "score_models",
        lambda model_, record, skill_profile, prev_correct=None, model_ids=None, lam=1.0: (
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

    result = routing_eval.run_route(
        model, _record("p"), {}, selector, _FailingStrongChannel(), _NoCloud()
    )

    assert result.selected_model_id == MEDIUM
    assert result.selected_device_id == "device-medium"
    assert result.is_cloud is False
    assert result.output == "medium-out"
    assert [d for d, _, _ in calls] == ["device-strong", "device-medium"]


def test_run_route_reports_cloud_when_local_exhausted(monkeypatch):
    """上云兜底：本地候选全部失败 → 上云；报告 is_cloud=True 而非首次预选。"""
    model = ScoreNet()
    selector = InstanceSelector(StaticDeviceRegistry())
    monkeypatch.setattr(
        routing_eval,
        "score_models",
        lambda model_, record, skill_profile, prev_correct=None, model_ids=None, lam=1.0: (
            [STRONG, MEDIUM, WEAK],
            {STRONG: 0.9, MEDIUM: 0.5, WEAK: 0.1},
        ),
    )

    class _Boom:
        def call(self, device_id: str, model_id: str, ctx):
            raise ModelExecutionError(model_id, "timeout", 45000.0, "boom")

    class _Cloud:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def execute(self, model_id: str, ctx):
            self.calls.append((model_id, ctx))
            return ("cloud-out", 3.0)

    cloud = _Cloud()
    result = routing_eval.run_route(model, _record("p"), {}, selector, _Boom(), cloud)

    assert result.is_cloud is True
    assert result.selected_device_id is None
    assert result.selected_model_id is None  # run_route 口径：上云时 selected_model_id 记 None
    assert result.output == "cloud-out"
    assert cloud.calls == [(STRONG, routing_eval.assemble_context(_record("p")))]


# ---------------------------------------------------------------- 分化 + 正确率


def _answer_table() -> dict:
    return {
        "p1": {WEAK: _entry(False), MEDIUM: _entry(True), STRONG: _entry(True)},
        "p2": {WEAK: _entry(True), MEDIUM: _entry(True), STRONG: _entry(True)},
        "p3": {WEAK: _entry(False), MEDIUM: _entry(False), STRONG: _entry(False)},
        "p4": {WEAK: _entry(False), MEDIUM: _entry(None), STRONG: _entry(True)},
    }


def test_differentiation_rate_counts_weak_wrong_strong_right():
    # 分化任务 = weak 错且 strong 对：p1、p4；p2 weak 对、p3 strong 错 → 不计入。
    assert routing_eval.differentiation_rate(_answer_table()) == 0.5


def test_differentiation_rate_nan_when_no_judged_weak_strong():
    table = {"p": {WEAK: _entry(None), STRONG: _entry(None)}}
    assert math.isnan(routing_eval.differentiation_rate(table))


def test_per_model_correct_rates_ignore_none():
    rates = routing_eval.per_model_correct_rates(_answer_table())
    assert rates[WEAK] == 0.25  # p2 对，p1/p3/p4 错 → 1/4
    assert abs(rates[MEDIUM] - 2 / 3) < 1e-9  # p1/p2 对，p3 错，p4 None → 2/3
    assert rates[STRONG] == 0.75  # p1/p2/p4 对，p3 错 → 3/4


# ---------------------------------------------------------------- 路由 vs 强基线


def test_evaluate_routed_vs_strong_matches_strong_baseline():
    records = {pid: _record(pid) for pid in _answer_table()}
    table = _answer_table()
    from train import build_queries

    queries = build_queries(table, records, {})
    model = ScoreNet()

    cmp = routing_eval.evaluate_routed_vs_strong(
        model, queries, table, records, {}
    )

    # p4 的 medium correct=None → query 只含 weak/strong；但强基线全都有 → n=4。
    assert cmp.n_prefixes == 4
    strong_correct = [
        table[p][STRONG].correct for p in _answer_table() if table[p][STRONG].correct is not None
    ]
    assert abs(cmp.strong_correct_rate - (sum(strong_correct) / len(strong_correct))) < 1e-9
    # 全量强基线（m2）：与配对子集区分；本用例两者恰好一致（所有前缀都有选中 verdict）。
    assert abs(cmp.strong_correct_rate_full - (sum(strong_correct) / len(strong_correct))) < 1e-9
    assert 0.0 <= cmp.routed_correct_rate <= 1.0
    # 时延 = input/input_tps + output/output_tps 的均值，非负。
    assert cmp.routed_latency_s >= 0
    assert cmp.strong_latency_s >= 0


def test_evaluate_routing_seed_produces_valid_metrics():
    # 构造 12 条 qmsum 前缀：strong 全对、weak 一半对、medium 全对。
    table: dict = {}
    records: dict = {}
    for i in range(12):
        pid = f"p{i}"
        records[pid] = _record(pid)
        table[pid] = {
            WEAK: _entry(i % 2 == 0),
            MEDIUM: _entry(True),
            STRONG: _entry(True),
        }

    result = routing_eval.evaluate_routing_seed(
        table, records, seed=0, train_frac=0.5, epochs=20
    )

    assert result.train_queries + result.test_queries == 12
    assert result.test_queries > 0
    assert 0.0 <= result.model_ndcg <= 1.0 + 1e-9
    assert 0.0 <= result.routed_correct_rate <= 1.0
    assert 0.0 <= result.strong_correct_rate <= 1.0
    assert 0.0 <= result.strong_correct_rate_full <= 1.0
    # strong 全对 → 强基线正确率 = 1.0。
    assert abs(result.strong_correct_rate - 1.0) < 1e-9
    assert abs(result.strong_correct_rate_full - 1.0) < 1e-9
    assert result.routed_latency_s >= 0
    assert result.strong_latency_s >= 0


# ---------------------------------------------------------------- 单档基线


def test_evaluate_tier_baseline_ignores_none():
    table = _answer_table()
    base = routing_eval.evaluate_tier_baseline(MEDIUM, list(table.keys()), table)
    # p4 的 medium correct=None 跳过；p1/p2 对、p3 错 → 2/3。
    assert base.n_prefixes == 3
    assert abs(base.correct_rate - 2 / 3) < 1e-9
    assert base.latency_s >= 0
    assert base.model_id == MEDIUM


def test_evaluate_tier_baseline_nan_when_no_judged():
    table = {"p": {WEAK: _entry(None), MEDIUM: _entry(None), STRONG: _entry(None)}}
    base = routing_eval.evaluate_tier_baseline(STRONG, ["p"], table)
    assert base.n_prefixes == 0
    assert math.isnan(base.correct_rate)
    assert math.isnan(base.latency_s)


# ---------------------------------------------------------------- 工具函数


def test_mean_std():
    mean, std = routing_eval._mean_std([2.0, 4.0])
    assert mean == 3.0
    assert abs(std - math.sqrt(2.0)) < 1e-9  # 样本标准差 ÷(n−1)，非总体 ÷n（m4）
    assert math.isnan(routing_eval._mean_std([])[0])


# ---------------------------------------------------------------- λ≠1（code-review T4）

def test_route_features_populates_non_default_lambda():
    feats = routing_eval.route_features(_record("p"), TIERS, {}, lam=0.5)
    for vec in feats.values():
        assert len(vec) == INPUT_DIM
        assert vec[-1] == 0.5


def test_score_models_accepts_non_default_lambda():
    model = ScoreNet()
    order, scores = routing_eval.score_models(model, _record("p"), {}, lam=2.0)
    assert sorted(order) == sorted(TIERS)
    assert set(scores) == set(TIERS)


# ---------------------------------------------------------------- 时延预算（红线 10）


def _boom_perf_counter():
    raise AssertionError("预算关闭时不该调用 perf_counter 计时")


def test_score_models_budget_off_by_default_no_timing(monkeypatch):
    model = ScoreNet()
    monkeypatch.setattr(routing_eval.router.time, "perf_counter", _boom_perf_counter)
    order, scores = routing_eval.score_models(model, _record("p"), {})
    assert sorted(order) == sorted(TIERS)
    assert set(scores) == set(TIERS)


def test_score_models_budget_log_continues_when_over_budget(monkeypatch):
    model = ScoreNet()
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(routing_eval.router.time, "perf_counter", lambda: next(ticks))
    order, scores = routing_eval.score_models(model, _record("p"), {}, budget_ms=1.0)
    assert sorted(order) == sorted(TIERS)
    assert set(scores) == set(TIERS)


def test_score_models_budget_reject_raises_when_over_budget(monkeypatch):
    model = ScoreNet()
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(routing_eval.router.time, "perf_counter", lambda: next(ticks))
    with pytest.raises(LatencyBudgetViolation):
        routing_eval.score_models(
            model, _record("p"), {}, budget_ms=1.0, budget_policy="reject"
        )


def test_run_route_accepts_non_default_lambda():
    model = ScoreNet()
    selector = InstanceSelector(StaticDeviceRegistry())
    calls: list[tuple[str, str, str]] = []

    class _FakeChannel:
        def call(self, device_id: str, model_id: str, ctx):
            calls.append((device_id, model_id, ctx))
            return ("out", 3.0)

    class _NoCloud:
        def execute(self, model_id: str, ctx):
            raise AssertionError("本地候选充足，不该上云")

    result = routing_eval.run_route(
        model, _record("p"), {}, selector, _FakeChannel(), _NoCloud(), lam=0.25
    )
    assert len(result.ranked) == 3
    assert result.selected_model_id == result.ranked[0]
