"""M1 数据模型：模型画像（docs/M1-详细设计.md §2）。

模型画像 = {id, 档位, API 模型名, endpoint, 输入/输出 token/s, 参数量}。
三档画像的实测值与 endpoint 由 :mod:`config` 提供（工单②）。

- ``input_tps`` / ``output_tps``：实测 token/s；
- ``param_b``：参数量（单位：十亿，B），用于内存占用预估，并作规模/能力先验特征进
  score 排序（:func:`router.profile_features` 第 3 维），不作速度代理；
- ``skills``：per-skill 能力画像，M1 由 SkillEval 认知诊断填充（工单③），默认为空；
- ``kind``：画像类型，``single``（单模型，默认）/ ``composite``（复合画像，MoA）。

复合画像（``kind == "composite"``，工单 M3.5-①）是**虚拟画像**：不绑单一 API 模型、
不进单设备绑定（留给 M3.5-②），但作为普通画像进 :func:`router.profile_features` 排序。
其专用字段：

- ``proposers``：提议者画像 id 列表（并行提议）；
- ``aggregator``：聚合者画像 id（对提议结果再聚合）；
- ``capability``：聚合后 per-skill 能力（先 = 聚合者 per-skill + 协作增益 offset 占位）；
- ``speed``：合成速度（并行 proposer + aggregator，慢于 single，占位待真机校准）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

# 画像 kind 常量。
KIND_SINGLE = "single"
KIND_COMPOSITE = "composite"


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """模型画像（不可变）。

    单模型画像与复合画像共用同一数据模型：复合画像把路由所需字段（input/output tps、
    param_b、skills）填成合成占位值，从而不改 :func:`router.profile_features` 即可进排序。
    """

    id: str  # 画像 id，全局唯一："model:<名称>:v<版本>"；复合画像如 "moa:strong+medium+weak"
    tier: str  # 档位：weak / medium / strong / judge；复合画像为 "composite"
    api_model: str  # 真实 API 模型名，如 "Qwen/Qwen2.5-7B-Instruct"；复合画像无单一模型，空串
    endpoint: str  # endpoint 名（见 config.ENDPOINTS）；复合画像为虚拟画像，空串
    input_tps: float  # 实测输入 token/s；复合画像为合成速度占位
    output_tps: float  # 实测输出 token/s；复合画像为合成速度占位
    param_b: float  # 参数量（B），用于内存预估 + 作规模/能力先验特征进 score 排序，不作速度代理；复合画像为 0（无单设备内存）
    skills: Mapping[str, float] = field(default_factory=dict)  # per-skill 能力画像
    # ---- 画像类型 ---- #
    kind: str = KIND_SINGLE  # single / composite
    # ---- 复合画像专用字段（kind == "composite" 时有效；single 保持默认空值） ---- #
    proposers: tuple[str, ...] = ()  # 提议者画像 id 列表（并行）
    aggregator: str | None = None  # 聚合者画像 id
    capability: Mapping[str, float] = field(default_factory=dict)  # 聚合后 per-skill 能力
    speed: float = 0.0  # 合成速度（token/s，占位，后续真机校准）

    @property
    def is_composite(self) -> bool:
        """是否为复合画像（虚拟画像，不进单设备绑定、不进真实 API 跑分）。"""
        return self.kind == KIND_COMPOSITE
