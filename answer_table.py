"""离线答案表 schema（docs/M1-详细设计.md §3）。

``answer_table[prefix][model_id] = AnswerEntry(correct, input_tokens, output_tokens, latency_ms)``

- ``prefix``：router-visible 上下文的键（TwinRouterBench 记录 id）；
- ``model_id``：模型画像 id（见 :mod:`config` 的 ``MODEL_PROFILES``）；
- ``input_tokens`` / ``output_tokens``：API ``usage`` 字段，供处理时延估算；
- ``latency_ms``：云侧实测延迟，仅供延迟对比、不进 V。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True, slots=True)
class AnswerEntry:
    """某模型对某 prefix 的一步跑分结果。

    ``correct`` 为 ``None`` 表示「④b 尚未判定」，是跑分管道（④a）写入的占位值；
    ④b 接入官方 evaluator 后回填 ``True``/``False``（超时/失败按约定填 ``False``）。
    """

    correct: bool | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.input_tokens < 0:
            raise ValueError("input_tokens 不能为负")
        if self.output_tokens < 0:
            raise ValueError("output_tokens 不能为负")
        if self.latency_ms < 0:
            raise ValueError("latency_ms 不能为负")


# answer_table[prefix][model_id] = AnswerEntry
AnswerTable = Dict[str, Dict[str, AnswerEntry]]


def new_answer_table() -> AnswerTable:
    """返回一张空的离线答案表。"""
    return {}
