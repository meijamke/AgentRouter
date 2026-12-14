"""schema.py 数据模型（模型画像）的单测。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from schema import KIND_COMPOSITE, KIND_SINGLE, ModelProfile


def _profile(**overrides) -> ModelProfile:
    base: dict = {
        "id": "model:qwen2.5-7b:v1",
        "tier": "weak",
        "api_model": "Qwen/Qwen2.5-7B-Instruct",
        "endpoint": "siliconflow",
        "input_tps": 39.7,
        "output_tps": 32.3,
        "param_b": 8,
    }
    base.update(overrides)
    return ModelProfile(**base)


def test_model_profile_fields_and_defaults():
    p = _profile()
    assert p.id == "model:qwen2.5-7b:v1"
    assert p.tier == "weak"
    assert p.api_model == "Qwen/Qwen2.5-7B-Instruct"
    assert p.endpoint == "siliconflow"
    assert p.input_tps == 39.7
    assert p.output_tps == 32.3
    assert p.param_b == 8
    # skills 默认为空画像，M1 由 SkillEval 认知诊断填充（工单③）。
    assert p.skills == {}
    # 单模型画像默认 kind=single，无复合画像专用字段。
    assert p.kind == KIND_SINGLE
    assert p.is_composite is False
    assert p.proposers == ()
    assert p.aggregator is None
    assert p.capability == {}
    assert p.speed == 0.0


def test_model_profile_skills_placeholder():
    p = _profile(skills={"code": 0.8, "retrieval": 0.6})
    assert p.skills == {"code": 0.8, "retrieval": 0.6}


def test_model_profile_immutable():
    p = _profile()
    with pytest.raises(FrozenInstanceError):
        p.id = "model:other:v1"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        p.output_tps = 0.0  # type: ignore[misc]


def test_composite_profile_fields():
    capability = {"code": 0.05, "tool": 0.05, "retrieval": 0.05, "summary": 0.05, "skill": 0.05}
    p = _profile(
        id="moa:strong+medium+weak",
        tier="composite",
        api_model="",
        endpoint="",
        input_tps=60.0,
        output_tps=60.0,
        param_b=0.0,
        skills=capability,
        kind=KIND_COMPOSITE,
        proposers=("model:deepseek-v4.1-flash:v1", "model:qwen2.5-32b:v1", "model:qwen2.5-7b:v1"),
        aggregator="model:deepseek-v4.1-flash:v1",
        capability=capability,
        speed=60.0,
    )
    assert p.kind == KIND_COMPOSITE
    assert p.is_composite is True
    assert p.tier == "composite"
    assert len(p.proposers) == 3
    assert p.aggregator == "model:deepseek-v4.1-flash:v1"
    assert p.capability == capability
    assert p.speed == 60.0
