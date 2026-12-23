"""模型画像三档 + endpoint 常量 + 密钥加载（docs/M1-详细设计.md §2）。

- 三档模型画像：weak / medium / strong（实测 input/output token/s）。
- 参数量 ``param_b``：用于内存预估，并作规模/能力先验特征进 score 排序，不作速度代理。
- MoA 复合画像 ``moa:strong+medium+weak``（工单 M3.5-①，虚拟画像，不进单设备绑定）。
- 密钥从 ``~/.agentrouter/secrets.json`` 读取（:func:`load_secrets`），
  严禁走环境变量（DSH 执行环境会剥掉含 ``KEY`` 的变量），严禁打印/回显密钥。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from schema import KIND_COMPOSITE, ModelProfile
from skill_eval import SKILLS


def _original_base_url() -> str:
    """original endpoint 的 baseURL 从 ~/.agentrouter/secrets.json 读（内部地址，不入库）。"""
    p = Path.home() / ".agentrouter" / "secrets.json"
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            v = data.get("ORIGINAL_BASE_URL")
            if isinstance(v, str) and v.strip():
                return v.strip()
    except Exception:
        pass
    return ""


# endpoint 名 → baseURL。original 是自建内部 endpoint，baseURL 不入库（读 secrets.json）。
ENDPOINTS: Mapping[str, str] = {
    "siliconflow": "https://api.siliconflow.cn/v1",
    "original": _original_base_url(),
}

# 三档模型画像（统一 SiliconFlow；速度 tps 为实测值，见各档 input_tps/output_tps）。
_WEAK = ModelProfile(
    id="model:qwen2.5-7b:v1",
    tier="weak",
    api_model="Qwen/Qwen2.5-7B-Instruct",
    endpoint="siliconflow",
    input_tps=550,
    output_tps=100.0,
    param_b=7,
)
_MEDIUM = ModelProfile(
    id="model:qwen2.5-32b:v1",
    tier="medium",
    api_model="Qwen/Qwen2.5-32B-Instruct",
    endpoint="siliconflow",
    input_tps=539,
    output_tps=80.0,
    param_b=32,
)
_STRONG = ModelProfile(
    id="model:deepseek-v4.1-flash:v1",
    tier="strong",
    api_model="deepseek-ai/DeepSeek-V4.1-Flash",
    endpoint="siliconflow",
    input_tps=467,
    output_tps=150.0,
    param_b=671,
)
# judge 画像：独立强模型（不参与三档路由，仅 evaluator 判 correct 用）。
_JUDGE = ModelProfile(
    id="model:deepseek-v4-pro:v1",
    tier="judge",
    api_model="DeepSeek-V4-Pro",
    endpoint="original",
    input_tps=200,
    output_tps=72.0,
    param_b=671,
)

# ---- MoA 复合画像（工单 M3.5-①）----

# 第一个复合画像 id。
MOA_ID = "moa:strong+medium+weak"

# 协作增益 offset（能力内插）：聚合后能力 = 聚合者(strong) 的 per-skill + 本常量（占位，
# 后续真机校准）。strong 的 per-skill 由 skill_eval 在运行时生成，static config 只存
# offset，路由时由 routing_eval.composite_skill_profile 叠加（工单 M3.5-④）。
MOA_COOP_GAIN_OFFSET = 0.05

# 复合画像速度（token/s）「速度连续映射」（工单 M3.5-④）：由聚合者 strong 实测速度连续
# 映射得到——输入速度 = strong 输入速度（聚合者读入全文，落在 score 训练分布 [467,550]
# 内）；输出速度 = strong 输出速度 / 2（proposer→aggregator 两轮串行输出，慢于 single）。
# 原「单值占位同时填 input/output」会让 input_tps 落在训练分布外，造成 score 画像特征
# 失配。数值为占位，后续真机校准。
MOA_INPUT_TPS = _STRONG.input_tps  # 467.0
MOA_OUTPUT_TPS = _STRONG.output_tps / 2.0  # 75.0

# 复合画像是虚拟画像：api_model/endpoint 为空串；param_b 用聚合者 strong 的 671（复合
# 档位 = 聚合者档位，落在 score 训练分布 [7,671] 内，原 0 落在分布外）；input_tps/
# output_tps 用上面的连续映射速度；skills/capability 存协作增益 offset 占位。从而不改
# score 网络结构即可当普通画像进排序（不进单设备绑定，留给 M3.5-②）。
_MOA_CAPABILITY: dict[str, float] = {s: MOA_COOP_GAIN_OFFSET for s in SKILLS}
_MOA = ModelProfile(
    id=MOA_ID,
    tier="composite",
    api_model="",
    endpoint="",
    input_tps=MOA_INPUT_TPS,
    output_tps=MOA_OUTPUT_TPS,
    param_b=_STRONG.param_b,
    skills=_MOA_CAPABILITY,
    kind=KIND_COMPOSITE,
    proposers=(_STRONG.id, _MEDIUM.id, _WEAK.id),
    aggregator=_STRONG.id,
    capability=_MOA_CAPABILITY,
    speed=MOA_OUTPUT_TPS,
)

# 档位 → 画像（复合画像不进档位：它是虚拟画像，不进三档路由候选、不进单设备绑定）。
MODEL_TIERS: Mapping[str, ModelProfile] = {
    "weak": _WEAK,
    "medium": _MEDIUM,
    "strong": _STRONG,
}

# 画像 id → 画像（路由器输出画像 id 排序，按此 key 查；judge / 复合画像额外挂入）。
MODEL_PROFILES: dict[str, ModelProfile] = {p.id: p for p in MODEL_TIERS.values()}
MODEL_PROFILES[_JUDGE.id] = _JUDGE
MODEL_PROFILES[_MOA.id] = _MOA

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
