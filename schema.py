"""M1 数据模型：模型画像（docs/M1-详细设计.md §2）。

模型画像 = {id, 档位, API 模型名, endpoint, 输入/输出 token/s, 参数量}。
三档画像的实测值与 endpoint 由 :mod:`config` 提供（工单②）。

- ``input_tps`` / ``output_tps``：实测 token/s；
- ``param_b``：参数量（单位：十亿，B），仅用于内存占用预估，不作速度代理；
- ``skills``：per-skill 能力画像，M1 由 SkillEval 认知诊断填充（工单③），默认为空。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """模型画像（不可变）。"""

    id: str  # 画像 id，全局唯一："model:<名称>:v<版本>"
    tier: str  # 档位：weak / medium / strong
    api_model: str  # 真实 API 模型名，如 "Qwen/Qwen2.5-7B-Instruct"
    endpoint: str  # endpoint 名（见 config.ENDPOINTS）
    input_tps: float  # 实测输入 token/s
    output_tps: float  # 实测输出 token/s
    param_b: float  # 参数量（B），仅内存预估，不作速度代理
    skills: Mapping[str, float] = field(default_factory=dict)  # per-skill 能力画像
