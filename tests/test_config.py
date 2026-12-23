"""config.py 模型画像三档、endpoint 与密钥加载（load_secrets）的单测。"""

from __future__ import annotations

import json

import pytest

from config import ENDPOINTS, MODEL_PROFILES, MODEL_TIERS, Secrets, load_secrets
from config import MOA_COOP_GAIN_OFFSET, MOA_ID, MOA_INPUT_TPS, MOA_OUTPUT_TPS
from schema import KIND_COMPOSITE, ModelProfile


def _write_secrets(tmp_path, silicon: str = "si-test-1", original: str = "ok-test-2"):
    path = tmp_path / "secrets.json"
    path.write_text(
        json.dumps({"SILICONFLOW_API_KEY": silicon, "ORIGINAL_API_KEY": original}),
        encoding="utf-8",
    )
    return path


def test_endpoints_match_design():
    assert ENDPOINTS["siliconflow"] == "https://api.siliconflow.cn/v1"
    # original 是自建内部 endpoint，baseURL 从 secrets.json 读、不入库，这里只验类型。
    assert isinstance(ENDPOINTS["original"], str)


def test_three_tiers_with_measured_tps_and_params():
    # tps 数值由 operator 真机实测回填（占位值 / 实测值会变），此处只验正数、不写死具体值；
    # 档位身份（id/api_model/endpoint）与参数量 param_b 是稳定结构字段，照常精确断言。
    assert set(MODEL_TIERS) == {"weak", "medium", "strong"}

    weak = MODEL_TIERS["weak"]
    assert weak.id == "model:qwen2.5-7b:v1"
    assert weak.api_model == "Qwen/Qwen2.5-7B-Instruct"
    assert weak.endpoint == "siliconflow"
    assert weak.input_tps > 0
    assert weak.output_tps > 0
    assert weak.param_b == 7

    medium = MODEL_TIERS["medium"]
    assert medium.id == "model:qwen2.5-32b:v1"
    assert medium.api_model == "Qwen/Qwen2.5-32B-Instruct"
    assert medium.endpoint == "siliconflow"
    assert medium.input_tps > 0
    assert medium.output_tps > 0
    assert medium.param_b == 32

    strong = MODEL_TIERS["strong"]
    assert strong.id == "model:deepseek-v4.1-flash:v1"
    assert strong.api_model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert strong.endpoint == "siliconflow"
    assert strong.input_tps > 0
    assert strong.output_tps > 0
    assert strong.param_b == 671


def test_profiles_indexed_by_id():
    # 三档 + judge 单独画像（judge 不进档位）+ MoA 复合画像（虚拟，不进档位/不绑定设备）。
    assert set(MODEL_PROFILES) == {p.id for p in MODEL_TIERS.values()} | {
        "model:deepseek-v4-pro:v1",
        MOA_ID,
    }
    judge = MODEL_PROFILES["model:deepseek-v4-pro:v1"]
    assert judge.tier == "judge"
    assert judge.api_model == "DeepSeek-V4-Pro"
    assert judge.endpoint == "original"
    assert all(isinstance(p, ModelProfile) for p in MODEL_PROFILES.values())


def test_composite_profile_moa_strong_medium_weak():
    moa = MODEL_PROFILES[MOA_ID]
    assert moa.kind == KIND_COMPOSITE
    assert moa.is_composite is True
    assert moa.tier == "composite"
    # 提议者 = strong/medium/weak 三档，聚合者 = strong。
    assert moa.proposers == (
        MODEL_TIERS["strong"].id,
        MODEL_TIERS["medium"].id,
        MODEL_TIERS["weak"].id,
    )
    assert moa.aggregator == MODEL_TIERS["strong"].id
    # 聚合后能力 = 协作增益 offset 占位（每 skill 一个常量，后续真机校准）。
    assert set(moa.capability) == {"code", "tool", "retrieval", "summary", "skill"}
    assert all(v == MOA_COOP_GAIN_OFFSET for v in moa.capability.values())
    # 合成速度 = 输出速度占位（速度连续映射：strong 输出速度 / 2），慢于 single。
    assert moa.speed == MOA_OUTPUT_TPS
    assert moa.speed < MODEL_TIERS["strong"].output_tps
    # 虚拟画像：无单一 API 模型 / endpoint；param_b 用聚合者档位（落在训练分布）。
    assert moa.api_model == ""
    assert moa.endpoint == ""
    assert moa.param_b == MODEL_TIERS["strong"].param_b
    # 路由字段走速度连续映射：输入速度 = 聚合者输入速度，输出速度 = strong / 2。
    assert moa.input_tps == MOA_INPUT_TPS
    assert moa.input_tps == MODEL_TIERS["strong"].input_tps
    assert moa.output_tps == MOA_OUTPUT_TPS
    assert moa.skills == moa.capability


def test_composite_profile_not_in_tiers_and_not_bound_to_device():
    # 复合画像不进三档路由候选、不进单设备绑定（留给 M3.5-②）。
    assert MOA_ID not in {p.id for p in MODEL_TIERS.values()}
    from device_env import DEVICE_MODELS

    assert MOA_ID not in DEVICE_MODELS.values()


def test_load_secrets_reads_file(tmp_path, capsys):
    path = _write_secrets(tmp_path, silicon="si-secret", original="or-secret")
    secrets = load_secrets(path)
    assert secrets.siliconflow_api_key == "si-secret"
    assert secrets.original_api_key == "or-secret"

    # 不打印 key：调用过程 stdout/stderr 不含密钥值。
    captured = capsys.readouterr()
    both = captured.out + captured.err
    assert "si-secret" not in both
    assert "or-secret" not in both


def test_secrets_repr_masks_keys():
    s = Secrets(siliconflow_api_key="si-secret", original_api_key="or-secret")
    r = repr(s)
    assert "si-secret" not in r
    assert "or-secret" not in r


def test_load_secrets_ignores_environment(tmp_path, monkeypatch):
    # 即使环境里存在同名变量，也必须只读文件、绝不回退到环境变量。
    monkeypatch.setenv("SILICONFLOW_API_KEY", "env-leak")
    monkeypatch.setenv("ORIGINAL_API_KEY", "env-leak-2")
    path = _write_secrets(tmp_path, silicon="file-si", original="file-or")
    secrets = load_secrets(path)
    assert secrets.siliconflow_api_key == "file-si"
    assert secrets.original_api_key == "file-or"


def test_load_secrets_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="密钥"):
        load_secrets(tmp_path / "nope.json")


def test_load_secrets_missing_key(tmp_path):
    path = tmp_path / "secrets.json"
    path.write_text(json.dumps({"SILICONFLOW_API_KEY": "only-one"}), encoding="utf-8")
    with pytest.raises(KeyError, match="ORIGINAL_API_KEY"):
        load_secrets(path)


def test_load_secrets_bad_json(tmp_path):
    path = tmp_path / "secrets.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_secrets(path)
