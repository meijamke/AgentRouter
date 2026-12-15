"""M3.5-④ λ 接线：复合画像路由在两种 λ 下的对照单测（合成数据，纯 CPU 无网络无密钥）。"""

from __future__ import annotations

import pytest

import config
import routing_eval
import train
from answer_table import AnswerEntry
from router import (
    COMPOSITE_LAMBDA_DEFAULT,
    LAMBDA_LATENCY,
    LAMBDA_QUALITY,
    LAMBDA_MAX,
    LAMBDA_MIN,
    ScoreNet,
)

WEAK = "model:qwen2.5-7b:v1"
MED = "model:qwen2.5-32b:v1"
STR = "model:deepseek-v4.1-flash:v1"
N_PREFIX = 40  # 20 个「分化」前缀（weak 错/strong 对）+ 20 个全员对


# ---------------------------------------------------------------- 合成数据

def _records(n: int = N_PREFIX) -> dict[str, dict]:
    return {
        f"p{i}": {
            "benchmark": "mtrag",
            "messages": [{"role": "user", "content": f"query-{i}"}],
            "instance_id": f"inst-{i}",
            "step_index": 1,
            "total_steps": 1,
        }
        for i in range(n)
    }


def _answer_table(n: int = N_PREFIX) -> dict[str, dict[str, AnswerEntry]]:
    """输入重/输出轻（mtrag 检索型：strong input_tps=467 最低 → 最慢）。

    偶数 i 为「分化」前缀：weak 错、medium/strong 对（质量与速度相反，λ 才有区分度）。
    """
    table: dict[str, dict[str, AnswerEntry]] = {}
    for i in range(n):
        weak_correct = i % 2 == 1  # 一半前缀 weak 错
        table[f"p{i}"] = {
            WEAK: AnswerEntry(correct=weak_correct, input_tokens=1500, output_tokens=50),
            MED: AnswerEntry(correct=True, input_tokens=1500, output_tokens=50),
            STR: AnswerEntry(correct=True, input_tokens=1500, output_tokens=50),
        }
    return table


def _skill_profile() -> dict[str, dict[str, float]]:
    """能力内插基数：strong 是质量领先者（与 M1 实测 mtrag/qmsum 相近的量级）。"""
    return {
        STR: {"code": 0.0, "tool": 0.0, "retrieval": 0.95, "summary": 0.90, "skill": 0.0},
        MED: {"code": 0.0, "tool": 0.0, "retrieval": 0.75, "summary": 0.70, "skill": 0.0},
        WEAK: {"code": 0.0, "tool": 0.0, "retrieval": 0.55, "summary": 0.50, "skill": 0.0},
    }


def _train_lambda_conditioned() -> ScoreNet:
    return train.train_lambda_conditioned_score_net(
        _answer_table(), _records(), _skill_profile(), epochs=200, lr=0.05, seed=0
    )


# ---------------------------------------------------------------- λ 常量与画像

def test_lambda_constants_quality_latency_and_default():
    # 质量优先 = accurate 下界（小 λ），延迟优先 = faster 上界（大 λ）。
    assert LAMBDA_QUALITY == LAMBDA_MIN == 0.25
    assert LAMBDA_LATENCY == LAMBDA_MAX == 4.0
    # 默认延迟优先（默认不走 MoA）。
    assert COMPOSITE_LAMBDA_DEFAULT == LAMBDA_LATENCY


def test_composite_features_fall_inside_training_distribution():
    # 速度连续映射 + 参数量落在训练分布内（M3.5-④ 任务①）。
    moa = config.MODEL_PROFILES[config.MOA_ID]
    strong = config.MODEL_TIERS["strong"]
    assert moa.input_tps == strong.input_tps  # 467（聚合者读入全文）
    assert moa.output_tps == strong.output_tps / 2.0  # 75（两轮串行输出，慢于 single）
    assert moa.output_tps < strong.output_tps
    assert moa.param_b == strong.param_b  # 671（复合档位 = 聚合者档位）


# ---------------------------------------------------------------- 能力内插

def test_composite_skill_profile_interpolates_and_clamps():
    sp = _skill_profile()
    skills = routing_eval.composite_skill_profile(sp)
    agg = sp[STR]
    for s in ("code", "tool", "retrieval", "summary", "skill"):
        assert skills[s] == min(1.0, agg[s] + config.MOA_COOP_GAIN_OFFSET)
    # summary 0.90 + 0.05 = 0.95（未超界）；retrieval 0.95 + 0.05 = 1.0（夹到 1）。
    assert skills["summary"] == pytest.approx(0.95)
    assert skills["retrieval"] == pytest.approx(1.0)


def test_skill_profile_with_composite_adds_composite_key():
    sp = _skill_profile()
    merged = routing_eval.skill_profile_with_composite(sp)
    assert config.MOA_ID in merged
    assert merged[config.MOA_ID] == routing_eval.composite_skill_profile(sp)


# ---------------------------------------------------------------- 对照：两种 λ 路由输出

def test_lambda_controls_composite_top1_vs_fallback():
    """核心对照：质量优先 λ=0.25 → 复合档 top-1；延迟优先 λ=4.0 → 回落 single。"""
    model = _train_lambda_conditioned()
    records = _records()
    sp = _skill_profile()

    quality_top1 = 0
    latency_fallback = 0
    n = 0
    for prefix_id in records:
        q_rank = routing_eval.rank_models_with_composite(
            model, records[prefix_id], sp, lam=LAMBDA_QUALITY
        )
        l_rank = routing_eval.rank_models_with_composite(
            model, records[prefix_id], sp, lam=LAMBDA_LATENCY
        )
        assert config.MOA_ID in q_rank and config.MOA_ID in l_rank  # 候选含复合画像
        if q_rank[0] == config.MOA_ID:
            quality_top1 += 1
        if l_rank[0] != config.MOA_ID:
            latency_fallback += 1
        n += 1

    # 两种 λ 下路由输出对照：质量优先时复合档绝大多数 top-1，延迟优先时绝大多数回落。
    assert quality_top1 / n > 0.8
    assert latency_fallback / n > 0.8


def test_default_rank_is_latency_first():
    """默认参数（不传 λ）走延迟优先：复合档回落，不占 top-1。"""
    model = _train_lambda_conditioned()
    records = _records()
    sp = _skill_profile()
    fallback = 0
    n = 0
    for prefix_id in records:
        order = routing_eval.rank_models_with_composite(model, records[prefix_id], sp)
        if order[0] != config.MOA_ID:
            fallback += 1
        n += 1
    assert fallback / n > 0.8