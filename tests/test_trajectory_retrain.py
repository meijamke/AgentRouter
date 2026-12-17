"""M3-⑦ trajectory_retrain.py（轨迹→训练格式转换 + 重训编排 + 对照）的单测。

覆盖：
- steps_to_answer_table：observations → answer_table[prefix][model_id] = AnswerEntry，
  correct=success、latency_ms=端到端真实时延、token 搬运，success=None 保留 correct=None；
- steps_to_records：→ records（id/instance_id/step_index/benchmark/messages）；
- dataset_from_steps：一步到位；
- retrain_from_steps：复用 skill_eval + train.build_queries + train.train_score_net，
  只喂真实设备轨迹建的答案表，产出可查询的 queries（每步 3 候选）；
- evaluate_on_steps / compare_retrained_vs_baseline：重训版（学正确排序）在真实设备
  评测集上优于「学错排序」的基线，证明对照逻辑正确。
"""

from __future__ import annotations

import math

import pytest
import routing_eval
import torch
import trajectory_retrain
from answer_table import AnswerEntry
from device_trajectory import DeviceTrajectoryStep, StepObservation
from router import ScoreNet
from trajectory_retrain import (
    ComparisonResult,
    compare_retrained_vs_baseline,
    dataset_from_steps,
    evaluate_on_steps,
    retrain_from_steps,
    retrained_beats_baseline,
    steps_to_answer_table,
    steps_to_records,
)

WEAK = routing_eval.WEAK_ID
MEDIUM = routing_eval.MEDIUM_ID
STRONG = routing_eval.STRONG_ID
TIERS = [WEAK, MEDIUM, STRONG]


def _obs(success: bool, *, out_tokens: int = 10, latency: float = 5.0) -> StepObservation:
    return StepObservation(
        success=success,
        end_to_end_latency_ms=latency,
        input_tokens=100,
        output_tokens=out_tokens,
    )


def _step(iid: str, *, strong=True, medium=False, weak=False) -> DeviceTrajectoryStep:
    """一个单步实例的轨迹 step，三档全观测（训练所需的完整 answer_table 一行）。"""
    ctx = "prefix " + "word " * (int(iid[-1]) if iid[-1].isdigit() else 1)
    return DeviceTrajectoryStep(
        instance_id=iid,
        step_index=0,
        benchmark="qmsum",
        context=f"user: {ctx}",
        ranked=(STRONG, MEDIUM, WEAK),
        scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
        selected_model_id=STRONG,
        selected_device_id="device-strong",
        is_cloud=False,
        output="out",
        observations={
            # 弱模型慢且错、中模型更慢且错、强模型对且快 → V 排序强>弱>中（无并列）。
            WEAK: _obs(weak, out_tokens=50),
            MEDIUM: _obs(medium, out_tokens=100),
            STRONG: _obs(strong, out_tokens=1),
        },
        total_steps=1,
    )


# ---------------------------------------------------------------- 转换


def test_steps_to_answer_table_roundtrip():
    steps = [_step("inst0"), _step("inst1")]
    at = steps_to_answer_table(steps)

    assert set(at) == {"inst0@0", "inst1@0"}
    entry = at["inst0@0"][STRONG]
    assert entry.correct is True
    assert entry.input_tokens == 100
    assert entry.output_tokens == 1
    assert entry.latency_ms == 5.0


def test_steps_to_answer_table_preserves_none_correct():
    step = DeviceTrajectoryStep(
        instance_id="i",
        step_index=0,
        benchmark="qmsum",
        context="user: c",
        ranked=(STRONG,),
        scores={STRONG: 1.0},
        selected_model_id=STRONG,
        selected_device_id="d",
        is_cloud=False,
        output=None,
        observations={STRONG: StepObservation(success=None, end_to_end_latency_ms=1.0)},
    )
    at = steps_to_answer_table([step])
    assert at["i@0"][STRONG].correct is None


def test_steps_to_records():
    records = steps_to_records([_step("inst0")])
    rec = records["inst0@0"]
    assert rec["id"] == "inst0@0"
    assert rec["instance_id"] == "inst0"
    assert rec["step_index"] == 0
    assert rec["benchmark"] == "qmsum"
    assert rec["messages"] == [{"role": "user", "content": rec["messages"][0]["content"]}]
    assert rec["messages"][0]["content"].startswith("user: prefix ")


def test_steps_to_records_preserves_original_messages():
    # 真实多轮 messages 原样保留（m13），不再把 context 拍成单条 user 丢多轮结构。
    msgs = [
        {"role": "user", "content": "第一步"},
        {"role": "assistant", "content": "回答"},
        {"role": "user", "content": "继续"},
    ]
    step = DeviceTrajectoryStep(
        instance_id="inst0",
        step_index=0,
        benchmark="qmsum",
        context="user: c",
        ranked=(STRONG,),
        scores={STRONG: 1.0},
        selected_model_id=STRONG,
        selected_device_id="d",
        is_cloud=False,
        output="out",
        messages=tuple(msgs),
        observations={STRONG: _obs(True)},
    )
    rec = steps_to_records([step])["inst0@0"]
    assert rec["messages"] == msgs


def test_steps_to_records_falls_back_to_single_user_message():
    # 旧格式/合成 step（无原始 messages）→ 回退成单条 user 消息。
    step = _step("inst0")
    rec = steps_to_records([step])["inst0@0"]
    assert rec["messages"] == [{"role": "user", "content": step.context}]


def test_dataset_from_steps():
    steps = [_step("inst0"), _step("inst1")]
    answer_table, records = dataset_from_steps(steps)
    assert set(answer_table) == set(records) == {"inst0@0", "inst1@0"}
    assert isinstance(answer_table["inst0@0"][STRONG], AnswerEntry)


# ---------------------------------------------------------------- 重训编排（复用 train.py）


def test_retrain_from_steps_reuses_train():
    steps = [_step(f"inst{i}") for i in range(20)]  # 20 个单步实例，每步 3 候选
    model, queries, skill_profile = retrain_from_steps(steps, epochs=100, seed=0)

    assert isinstance(model, ScoreNet)
    assert len(queries) == 20
    # 每步 3 个 correct 非 None 候选（完整答案表 → 可训 ranking）。
    assert all(len(q.model_ids) == 3 for q in queries)
    # 画像由 train 集聚合（qmsum → summary skill），strong 全对 → skill=1.0。
    assert skill_profile.get(STRONG, {}).get("summary") == 1.0
    assert skill_profile.get(WEAK, {}).get("summary") == 0.0


def test_retrain_from_steps_empty_queries_raises():
    """空样本：无可训排序样本时显式报可诊断 ValueError，而非 torch.cat([]) 的 RuntimeError。"""
    with pytest.raises(ValueError, match="训练样本"):
        retrain_from_steps([])


def test_retrain_from_steps_all_none_correct_raises():
    """success 全为 None（未接 judge）→ build_queries 丢弃全部 → 同样显式报可诊断错误。"""
    steps = [
        DeviceTrajectoryStep(
            instance_id=f"inst{i}",
            step_index=0,
            benchmark="qmsum",
            context="user: c",
            ranked=TIERS,
            scores={WEAK: 0.1, MEDIUM: 0.5, STRONG: 0.9},
            selected_model_id=STRONG,
            selected_device_id="d",
            is_cloud=False,
            output="out",
            observations={m: StepObservation(success=None) for m in TIERS},
        )
        for i in range(3)
    ]
    with pytest.raises(ValueError, match="训练样本"):
        retrain_from_steps(steps)


# ---------------------------------------------------------------- 对照（重训 vs M1 基线）


def test_compare_retrained_wins_over_untrained_baseline():
    """对照逻辑：同一真实设备评测集上，重训版优于未训练（随机权重）基线。"""
    train_steps = [_step(f"inst{i}", strong=True, medium=False, weak=False) for i in range(30)]
    eval_steps = [_step(f"ev{i}", strong=True, medium=False, weak=False) for i in range(10)]

    retrained, _, skill_profile = retrain_from_steps(train_steps, epochs=200, seed=0)

    # 基线：未训练的随机权重 score 网络（当作「未在真实轨迹上训」的对照替身）。
    torch.manual_seed(123)
    baseline = ScoreNet()

    cmp = compare_retrained_vs_baseline(retrained, baseline, eval_steps, skill_profile)

    assert isinstance(cmp, ComparisonResult)
    assert cmp.n_eval_queries == 10
    assert cmp.retrained_wins is True
    assert cmp.retrained_ndcg > cmp.baseline_ndcg
    # 重训版学到 strong 首选 → 路由选中的都是正确的 strong（strong 全对 = 1.0）。
    assert cmp.retrained_routed_correct == 1.0


def test_evaluate_on_steps_returns_ndcg_and_routing():
    steps = [_step(f"inst{i}", strong=True, medium=False, weak=False) for i in range(10)]
    model, _, skill_profile = retrain_from_steps(steps, epochs=200, seed=0)
    result = evaluate_on_steps(model, steps, skill_profile)
    assert result.n_queries == 10
    assert 0.0 <= result.ndcg_mean <= 1.0
    assert result.strong_correct_rate == 1.0  # strong 全对


# ---------------------------------------------------------------- --save 退化门


def test_save_gate_rejects_degradation():
    """--save 退化门：多种子均值重训 NDCG 必须严格优于基线才放行，否则拒绝保存。"""
    assert retrained_beats_baseline(0.85, 0.80) is True          # 优于：放行
    assert retrained_beats_baseline(0.80, 0.85) is False         # 退化：拒绝
    assert retrained_beats_baseline(0.80, 0.80) is False         # 打平：严格优于才放行
    assert retrained_beats_baseline(0.80 + 5e-10, 0.80) is False  # 容差内：拒绝


def test_main_empty_seeds_short_circuits(monkeypatch, capsys):
    """--seeds "" → 空种子立即报错返回，不继续训练/保存（m14）。"""
    steps = [_step("inst0")]
    monkeypatch.setattr(trajectory_retrain, "load_device_trajectories", lambda path=None: steps)

    def _boom(_args):
        raise AssertionError("空种子应在基线训练前短路")

    monkeypatch.setattr(trajectory_retrain, "_load_or_train_baseline", _boom)
    rc = trajectory_retrain.main(["--seeds", ""])
    assert rc == 1
    assert "--seeds 解析为空" in capsys.readouterr().err


def test_main_save_refuses_on_degradation(monkeypatch, tmp_path):
    """退化时 main() 拒绝写 saved 文件并返回非零（退化门接线到 --save）。"""
    steps = [_step(f"inst{i}") for i in range(10)]
    monkeypatch.setattr(trajectory_retrain, "load_device_trajectories", lambda path=None: steps)
    monkeypatch.setattr(trajectory_retrain, "_load_or_train_baseline", lambda args: ScoreNet())
    monkeypatch.setattr(
        trajectory_retrain,
        "compare_retrained_vs_baseline",
        lambda retrained, baseline, eval_steps, skill_profile, **kw: ComparisonResult(
            n_eval_queries=3,
            retrained_ndcg=0.70,
            baseline_ndcg=0.90,
            retrained_routed_correct=0.5,
            baseline_routed_correct=0.9,
        ),
    )

    save_path = tmp_path / "retrained.pt"
    rc = trajectory_retrain.main(["--seeds", "0,1", "--epochs", "20", "--save", str(save_path)])

    assert rc == 1
    assert not save_path.exists()


# ---------------------------------------------------------------- 空边界（T5）

def test_evaluate_on_steps_empty_is_nan_boundary():
    # 零评测查询：n_queries=0，NDCG/正确率退化为 NaN（不崩溃，记录「无评测数据」边界）。
    res = evaluate_on_steps(ScoreNet(), [], {})
    assert res.n_queries == 0
    assert math.isnan(res.ndcg_mean)
    assert math.isnan(res.routed_correct_rate)


def test_main_empty_seeds_returns_error(monkeypatch):
    # --seeds 解析为空 → 提示并返回非零（不进入 seeds[0] IndexError / NaN 静默路径）。
    steps = [_step("inst0")]
    monkeypatch.setattr(trajectory_retrain, "load_device_trajectories", lambda path=None: steps)
    rc = trajectory_retrain.main(["--seeds", ""])
    assert rc == 1
