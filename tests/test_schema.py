"""schema.py 数据模型（模型画像）的单测。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from schema import ModelProfile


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


def test_model_profile_skills_placeholder():
    p = _profile(skills={"code": 0.8, "retrieval": 0.6})
    assert p.skills == {"code": 0.8, "retrieval": 0.6}


def test_model_profile_immutable():
    p = _profile()
    with pytest.raises(FrozenInstanceError):
        p.id = "model:other:v1"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        p.output_tps = 0.0  # type: ignore[misc]
