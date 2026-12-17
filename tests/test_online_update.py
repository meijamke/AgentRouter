"""M2 在线更新 online_update.py 的单测（合成信号/轨迹，纯 CPU 无网络无密钥）。

覆盖工单 M2-⑤ 验收口径：
- 替代信号 → 训练样本：progress_quality / soft_correct / credit_importance_from_record /
  build_update_query（软标签落到被执行模型、未执行中性、无信号跳过）/ build_update_queries（按 query 关联）；
- 新/旧对照：passes_gate 硬门分支；run_online_update 的 happy path（冷启动 → 精调提升 → 下发）
  与拦截分支（held-out 为空 / 精调样本为空 / 无样本 / 退化拦截）；
- 版本化下发：VersionedStore 的 deploy/load_current/current_version/版本递增；
- λ 条件化分支：同一轨迹不同 λ → 软 V 时延惩罚不同；特征末位 = λ。

「真实跑通」由 python -m online_update 读真实 trajectories/progress/credit 完成（真实替代信号）。
本文件单测只验纯逻辑，不调 API、不读真实 cache。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import online_update
import routing_eval
import self_credit
import train
from online_update import (
    UpdateOutcome,
    VersionedStore,
    build_update_queries,
    build_update_query,
    credit_importance_from_record,
    delay_for_candidate,
    passes_gate,
    progress_quality,
    run_online_update,
    soft_correct,
)
from router import INPUT_DIM, LAMBDA_DEFAULT
from train import Query, compute_group_values, split_prefixes

WEAK = "model:qwen2.5-7b:v1"
MEDIUM = "model:qwen2.5-32b:v1"
STRONG = "model:deepseek-v4.1-flash:v1"
TIERS = [WEAK, MEDIUM, STRONG]


def _trajectory(
    query_id="p1",
    selected=MEDIUM,
    ranked=(WEAK, MEDIUM, STRONG),
    latency_ms=3000.0,
    context="task context text to estimate tokens",
    output="an answer output text for token estimate",
):
    return SimpleNamespace(
        query_id=query_id,
        context=context,
        output=output,
        selected_model_id=selected,
        latency_ms=latency_ms,
        ranked=ranked,
        scores={},
    )


def _record(pid="p1", benchmark="qmsum"):
    return {
        "id": pid,
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": f"prefix {pid}"}],
        "step_index": 1,
        "total_steps": 1,
    }


# ---------------------------------------------------------------- 替代信号 → 软标签

def test_progress_quality_three_states_and_none():
    assert progress_quality("progressed") == 1.0
    assert progress_quality("stalled") == 0.5
    assert progress_quality("regressed") == 0.0
    assert progress_quality(None) is None
    assert progress_quality("sideways") is None
    assert progress_quality(1) is None  # 非字符串


def test_soft_correct_importance_weighted_quality():
    # 关键步（w=1）：软正确率 = 质量。
    assert soft_correct("progressed", 1.0) == 1.0
    assert soft_correct("regressed", 1.0) == 0.0
    assert soft_correct("stalled", 1.0) == 0.5
    # 非关键步（w=0）：不管质量都落到中性 0.5。
    assert soft_correct("progressed", 0.0) == 0.5
    assert soft_correct("regressed", 0.0) == 0.5
    # 判不了（w 缺失）→ 全额归因（只信 WPM）。
    assert soft_correct("progressed", None) == 1.0
    assert soft_correct("regressed", None) == 0.0
    # WPM 判不了 → 无信号。
    assert soft_correct(None, 1.0) is None


def test_soft_correct_clamps_importance_out_of_range():
    assert soft_correct("regressed", 2.0) == 0.0  # 夹到 1
    assert soft_correct("progressed", -1.0) == 0.5  # 夹到 0


def test_credit_importance_from_record():
    # M1 修复：credits 非空时优先取连续 credits[0]，不再被 key_steps[0]（布尔）降级。
    assert credit_importance_from_record({"credits": [0.6], "key_steps": [False]}) == 0.6
    assert credit_importance_from_record({"credits": [1.0], "key_steps": [False]}) == 1.0
    assert credit_importance_from_record({"credits": [0.3], "key_steps": [True]}) == 0.3
    assert credit_importance_from_record({"credits": [1.5], "key_steps": [True]}) == 1.0  # 夹到 1
    # credits 缺失 → 回退 key_steps[0]（二元信号）。
    assert credit_importance_from_record({"key_steps": [True]}) == 1.0
    assert credit_importance_from_record({"key_steps": [False]}) == 0.0
    # credits=null 且 key_steps 空 → 全额归因；空记录 → 全额归因。
    assert credit_importance_from_record({"key_steps": [], "credits": None}) == 1.0
    assert credit_importance_from_record({}) == 1.0


def test_credit_regression_credits_first_end_to_end():
    # code-review M1/T1 跨模块回归：credit_steps → credit_to_dict → credit_importance_from_record，
    # citations 空（key_steps 全 False）但 credits 非空时，消费端必须取 credits[0]（连续信号）。
    class _FakeClient:
        def __init__(self, output: str):
            self._output = output

        def complete(self, model_id, messages):
            return SimpleNamespace(status="ok", raw_output=self._output)

    sc = self_credit
    client = _FakeClient('{"summary": "solved", "citations": [], "credits": [0.6, 0.0, 0.4]}')
    result = sc.credit_steps(client, "model:deepseek-v4-pro:v1", ["a", "b", "c"])
    assert result is not None
    assert result.credits[0] == pytest.approx(0.6)
    assert result.key_steps == (False, False, False)  # 无 citation → 关键步全 False

    row = sc.credit_to_dict("p1", "model:deepseek-v4-pro:v1", result)
    assert credit_importance_from_record(row) == pytest.approx(0.6)  # 取 credits[0]，非 key_steps[0]=0


# ---------------------------------------------------------------- 时延

def test_delay_uses_tokens_over_tps_not_measured_latency():
    from config import MODEL_PROFILES

    fast = _trajectory(selected=MEDIUM, latency_ms=100.0)
    slow = _trajectory(selected=MEDIUM, latency_ms=99_999.0)
    # 时延用 tokens/tps 估算（与 M1 compute_delay 同口径），不随实测 latency_ms 变。
    for m in TIERS:
        d_fast = delay_for_candidate(fast, m, MODEL_PROFILES[m])
        d_slow = delay_for_candidate(slow, m, MODEL_PROFILES[m])
        assert d_fast == pytest.approx(d_slow)
        assert d_fast > 0


# ---------------------------------------------------------------- 替代信号 → 训练样本

def test_build_update_query_selected_soft_label_and_neutral_others():
    q = build_update_query(
        _trajectory(selected=MEDIUM),
        _record("p1"),
        "progressed",
        credit_importance=1.0,
    )
    assert q is not None
    assert q.prefix_id == "p1"
    assert q.model_ids == sorted(TIERS)
    # features 17 维，末位为 λ（默认 1）。
    for m, vec in q.features.items():
        assert len(vec) == INPUT_DIM
        assert vec[-1] == LAMBDA_DEFAULT
    # 被执行模型 soft_correct=1.0；未执行候选=0.5 中性——重建 correct 对照验证。
    delays = q.delays
    corrects = {m: (1.0 if m == MEDIUM else 0.5) for m in TIERS}
    expect = compute_group_values(corrects, delays, w_q=1.0, w_d=1.0, lam=1.0)
    for m in TIERS:
        assert q.values[m] == pytest.approx(expect[m])


def test_build_update_query_regressed_selected_soft_label_zero():
    q = build_update_query(
        _trajectory(selected=MEDIUM),
        _record("p1"),
        "regressed",
        credit_importance=1.0,
    )
    assert q is not None
    assert q.values[MEDIUM] <= 0.0 + 1e-9  # 软正确率 0 → V 不高于 0


def test_build_update_query_none_when_no_signal_or_no_selected():
    assert build_update_query(_trajectory(selected=MEDIUM), _record(), None, 1.0) is None
    assert build_update_query(_trajectory(selected=None), _record(), "progressed", 1.0) is None


def test_build_update_queries_joins_signals_and_skips_missing():
    records = {"p1": _record("p1"), "p2": _record("p2")}
    trajs = [_trajectory("p1", selected=MEDIUM), _trajectory("p2", selected=MEDIUM)]
    progress = {"p1": "progressed"}  # p2 无 WPM 信号
    qs = build_update_queries(trajs, records, progress, {})
    assert [q.prefix_id for q in qs] == ["p1"]
    # p3 记录缺失 → 即便有信号也跳过。
    qs2 = build_update_queries(
        [_trajectory("p3", selected=MEDIUM)], records, {"p3": "progressed"}, {}
    )
    assert qs2 == []


# ---------------------------------------------------------------- λ 条件化分支

def test_lambda_changes_soft_value_and_feature():
    traj = _trajectory(selected=MEDIUM, latency_ms=4495.0)
    q_fast = build_update_query(traj, _record(), "progressed", 1.0, lam=1.0, w_d=1.0)
    q_accurate = build_update_query(traj, _record(), "progressed", 1.0, lam=4.0, w_d=1.0)
    assert q_fast is not None and q_accurate is not None
    for m in TIERS:
        assert q_fast.features[m][-1] == 1.0
        assert q_accurate.features[m][-1] == 4.0
    # λ 放大时延惩罚：最慢候选的 V 随 λ 下降（时延归一化为 1 时 tps 已分化）。
    slowest = max(TIERS, key=lambda m: q_fast.delays[m])
    assert q_fast.delays[slowest] > min(q_fast.delays.values())  # 有相对差异，归一化非退化
    assert q_accurate.values[slowest] < q_fast.values[slowest]


# ---------------------------------------------------------------- 对照硬门

def test_passes_gate_thresholds():
    assert passes_gate(0.8, 0.9) is True   # 提升
    assert passes_gate(0.8, 0.8) is True   # 持平（不退化）
    assert passes_gate(0.8, 0.7) is False  # 退化拦截


# ---------------------------------------------------------------- 版本化下发

def test_versioned_store_deploy_increments_and_loads(tmp_path: Path):
    store = VersionedStore(tmp_path / "versions")
    assert store.current_version() is None
    assert store.load_current() is None

    v1 = store.deploy({"k": torch.zeros(2)})
    v2 = store.deploy({"k": torch.ones(2)})
    assert v1 == 1 and v2 == 2
    assert store.current_version() == 2
    loaded = store.load_current()
    assert loaded is not None
    assert bool(torch.equal(loaded["k"], torch.ones(2)))
    assert (tmp_path / "versions" / "v0001.pt").is_file()
    assert (tmp_path / "versions" / "v0002.pt").is_file()


def test_versioned_store_rebuilds_from_files_without_manifest(tmp_path: Path):
    store = VersionedStore(tmp_path)
    store.deploy({"k": torch.zeros(1)})
    store.deploy({"k": torch.zeros(1)})
    (tmp_path / "manifest.json").unlink()  # 丢 manifest，回退扫描 v*.pt
    assert store.current_version() == 2


# ---------------------------------------------------------------- 更新闭环

def _pattern_queries(prefix_ids, strong_first: bool) -> list[Query]:
    """构造「strong vs weak 相对软 V」模式不同的排序样本（w_d=0，V=软正确率）。"""
    queries = []
    for pid in prefix_ids:
        record = {"benchmark": "qmsum", "messages": [{"role": "user", "content": f"x {pid}"}]}
        feats = routing_eval.route_features(record, TIERS, {}, lam=1.0)
        soft = (
            {STRONG: 1.0, WEAK: 0.0, MEDIUM: 0.5}
            if strong_first
            else {STRONG: 0.0, WEAK: 1.0, MEDIUM: 0.5}
        )
        delays = {WEAK: 1.0, MEDIUM: 1.0, STRONG: 1.0}
        values = compute_group_values(soft, delays, w_q=1.0, w_d=0.0)
        queries.append(
            Query(prefix_id=pid, benchmark="qmsum", model_ids=TIERS, features=feats, delays=delays, values=values)
        )
    return queries


def test_run_online_update_cold_start_deploys(tmp_path: Path):
    queries = _pattern_queries([f"p{i}" for i in range(24)], strong_first=True)
    store = VersionedStore(tmp_path / "versions")
    outcome = run_online_update(
        queries, store=store, init_state=None,
        epochs=150, lr=0.05, seed=0, train_frac=0.75, holdout_seed=0,
    )
    assert outcome.deployed is True
    assert outcome.version == 1
    assert outcome.test_queries > 0
    # 冷启动无当前部署权重：old_ndcg 记 None（诚实），不再拿随机网络冒充旧基线（m10）。
    assert outcome.old_ndcg is None
    assert outcome.new_ndcg is not None
    assert (tmp_path / "versions" / "v0001.pt").is_file()


def test_run_online_update_regression_gate_blocks(tmp_path: Path):
    # 旧权重在「strong>weak」模式上训到近乎完美；本轮精调样本是「weak>strong」的反向
    # 模式 → 精调把新权重拽偏 → held-out（strong>weak）退化 → 防退化门拦下。
    ids = [f"p{i}" for i in range(30)]
    train_ids, test_ids = split_prefixes(ids, 0, train_frac=0.5)
    base_queries = _pattern_queries(ids, strong_first=True)
    init_state = train.train_score_net(base_queries, epochs=200, lr=0.05, seed=1).state_dict()

    queries = _pattern_queries(list(train_ids), strong_first=False) + _pattern_queries(list(test_ids), strong_first=True)
    outcome = run_online_update(
        queries, store=VersionedStore(tmp_path), init_state=init_state,
        epochs=200, lr=0.05, seed=0, train_frac=0.5, holdout_seed=0,
    )
    assert outcome.deployed is False
    assert outcome.version is None
    assert "退化" in outcome.gate_reason


def test_run_online_update_no_queries_blocks():
    outcome = run_online_update([])
    assert outcome.deployed is False
    assert "无可用替代信号" in outcome.gate_reason


def test_run_online_update_single_query_no_heldout_blocks(tmp_path: Path):
    queries = _pattern_queries(["p0"], strong_first=True)
    outcome = run_online_update(queries, store=VersionedStore(tmp_path))
    assert outcome.deployed is False
    assert ("held-out 为空" in outcome.gate_reason) or ("精调样本为空" in outcome.gate_reason)


def test_update_outcome_fields():
    o = UpdateOutcome(None, False, 0, 0, None, None, "reason")
    assert o.deployed is False
    assert o.gate_reason == "reason"