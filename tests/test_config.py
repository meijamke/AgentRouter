"""config.py 模型画像三档、endpoint 与密钥加载（load_secrets）的单测。"""

from __future__ import annotations

import json

import pytest

from config import ENDPOINTS, MODEL_PROFILES, MODEL_TIERS, Secrets, load_secrets
from schema import ModelProfile


def _write_secrets(tmp_path, silicon: str = "si-test-1", original: str = "ok-test-2"):
    path = tmp_path / "secrets.json"
    path.write_text(
        json.dumps({"SILICONFLOW_API_KEY": silicon, "ORIGINAL_API_KEY": original}),
        encoding="utf-8",
    )
    return path


def test_endpoints_match_design():
    assert ENDPOINTS["siliconflow"] == "https://api.siliconflow.cn/v1"
    assert ENDPOINTS["original"] == "http://113.46.219.251/v1"


def test_three_tiers_with_measured_tps_and_params():
    assert set(MODEL_TIERS) == {"weak", "medium", "strong"}

    weak = MODEL_TIERS["weak"]
    assert weak.id == "model:qwen2.5-7b:v1"
    assert weak.api_model == "Qwen/Qwen2.5-7B-Instruct"
    assert weak.endpoint == "siliconflow"
    assert weak.input_tps == 800
    assert weak.output_tps == 100.0
    assert weak.param_b == 7

    medium = MODEL_TIERS["medium"]
    assert medium.id == "model:qwen3.8-27b:v1"
    assert medium.api_model == "Qwen/Qwen3.8-27B"
    assert medium.endpoint == "siliconflow"
    assert medium.input_tps == 800
    assert medium.output_tps == 80.0
    assert medium.param_b == 27

    strong = MODEL_TIERS["strong"]
    assert strong.id == "model:deepseek-v4.1-flash:v1"
    assert strong.api_model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert strong.endpoint == "siliconflow"
    assert strong.input_tps == 500
    assert strong.output_tps == 150.0
    assert strong.param_b == 671


def test_profiles_indexed_by_id():
    # 三档 + judge 单独画像（judge 不进档位）。
    assert set(MODEL_PROFILES) == {p.id for p in MODEL_TIERS.values()} | {"model:deepseek-v4-pro:v1"}
    judge = MODEL_PROFILES["model:deepseek-v4-pro:v1"]
    assert judge.tier == "judge"
    assert judge.api_model == "deepseek-ai/DeepSeek-V4-Pro"
    assert judge.endpoint == "siliconflow"
    assert all(isinstance(p, ModelProfile) for p in MODEL_PROFILES.values())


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
