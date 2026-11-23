"""模型画像三档 + endpoint 常量 + 密钥加载（docs/M1-详细设计.md §2）。

- 三档模型画像：weak / medium / strong（实测 input/output token/s）。
- 参数量 ``param_b`` 仅用于内存预估，不作速度代理。
- 密钥从 ``~/.agentrouter/secrets.json`` 读取（:func:`load_secrets`），
  严禁走环境变量（DSH 执行环境会剥掉含 ``KEY`` 的变量），严禁打印/回显密钥。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from schema import ModelProfile

# endpoint 名 → baseURL。
ENDPOINTS: Mapping[str, str] = {
    "siliconflow": "https://api.siliconflow.cn/v1",
    "original": "http://113.46.219.251/v1",
}

# 三档模型画像（实测速度见 docs/M1-详细设计.md §2）。
_WEAK = ModelProfile(
    id="model:qwen3-8b:v1",
    tier="weak",
    api_model="Qwen/Qwen3-8B",
    endpoint="siliconflow",
    input_tps=39.7,
    output_tps=32.3,
    param_b=8,
)
_MEDIUM = ModelProfile(
    id="model:qwen2.5-32b:v1",
    tier="medium",
    api_model="Qwen/Qwen2.5-32B-Instruct",
    endpoint="siliconflow",
    input_tps=38.5,
    output_tps=48.0,
    param_b=32,
)
_STRONG = ModelProfile(
    id="model:deepseek-v4-pro:v1",
    tier="strong",
    api_model="DeepSeek-V4-Pro",
    endpoint="original",
    input_tps=13.8,
    output_tps=72.2,
    param_b=671,
)

# 档位 → 画像。
MODEL_TIERS: Mapping[str, ModelProfile] = {
    "weak": _WEAK,
    "medium": _MEDIUM,
    "strong": _STRONG,
}

# 画像 id → 画像（路由器输出画像 id 排序，按此 key 查）。
MODEL_PROFILES: Mapping[str, ModelProfile] = {p.id: p for p in MODEL_TIERS.values()}

# 密钥文件默认路径（~/.agentrouter/secrets.json）。
_SECRETS_PATH = Path.home() / ".agentrouter" / "secrets.json"


@dataclass(frozen=True, slots=True)
class Secrets:
    """API 密钥容器；``repr`` 打码，避免密钥泄露。"""

    siliconflow_api_key: str
    original_api_key: str

    def __repr__(self) -> str:
        return "Secrets(siliconflow_api_key='***', original_api_key='***')"


def load_secrets(path: str | Path | None = None) -> Secrets:
    """从 secrets.json 读取 ``SILICONFLOW_API_KEY`` / ``ORIGINAL_API_KEY``。

    ``path`` 为 None 时用默认 ``~/.agentrouter/secrets.json``。
    不读环境变量；不打印 key；文件缺失 / key 缺失 / JSON 非法时抛明确异常。
    """
    if path is None:
        path = _SECRETS_PATH
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少密钥文件：{path}。请在该文件放置 SILICONFLOW_API_KEY / ORIGINAL_API_KEY。"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"密钥文件不是合法 JSON：{path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"密钥文件顶层必须是 JSON 对象：{path}")

    def _require(name: str) -> str:
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            raise KeyError(f"密钥文件缺少 {name} 或值为空：{path}")
        return value

    return Secrets(
        siliconflow_api_key=_require("SILICONFLOW_API_KEY"),
        original_api_key=_require("ORIGINAL_API_KEY"),
    )
