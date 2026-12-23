"""上下文结构化特征抽取（docs/M1-详细设计.md §4「方案 C」）。

把 router-visible 的 prefix（``messages``）+ 步骤元数据抽成固定维向量，供
:mod:`router` 的 score 网络作输入。与文本 embedding 无关——只做结构化统计。

5 类结构化特征（全部 router-visible，**绝不用 gold tier / answer_table.correct
泄漏标签**）：

===============  ====================  ================================================
特征             维度                  含义
===============  ====================  ================================================
难度指示          1                   输入长度（字符数）对数归一化，越长越难
模式              3                    single / multi / tool one-hot（§1 三类上下文形态）
步数              2                    ``log1p(step_index)`` / ``log1p(total_steps)``
数字规模          1                    数字字符量对数归一化（区分数值/代码/API vs 散文）
上一步对错        1                    +1 对 / -1 错 / 0（第一步或单步无上一步，默认 0）
===============  ====================  ================================================

``FEATURE_DIM`` = 8（与 :mod:`router` 的 ``PROFILE_DIM`` 拼接成 score 网络 16 维输入）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

# ---- 模式（§1：single / multi / tool 三类上下文形态）

MODE_SINGLE = "single"
MODE_MULTI = "multi"
MODE_TOOL = "tool"
MODES: tuple[str, ...] = (MODE_SINGLE, MODE_MULTI, MODE_TOOL)

# benchmark（小写键名）→ 模式。mtRAG/QMSum 单轮= single；SWE-bench/PinchBench 多步= multi；BFCL= tool。
BENCHMARK_MODE: Mapping[str, str] = {
    "mtrag": MODE_SINGLE,
    "qmsum": MODE_SINGLE,
    "swebench": MODE_MULTI,
    "pinchbench": MODE_MULTI,
    "bfcl": MODE_TOOL,
}

# 长度/数字量归一化参考上限（对数内归一化到 ~[0,1]；只影响尺度，不影响排序）。
_LEN_REF = 100_000.0  # 字符
_DIGIT_REF = 10_000.0  # 数字字符个数

# 结构化特征维度（固定）。
FEATURE_DIM = 8


@dataclass(frozen=True, slots=True)
class ContextFeatures:
    """8 维结构化上下文特征（不可变，字段顺序即向量顺序）。

    映射说明：§7 数据模型的 ``StepState``（完整上下文 / 上一步输出 / 步数 / λ偏好）无独立
    具名 dataclass，落地为「本 8 维结构化特征 + :mod:`router` 的 λ（score 输入第 17 维）」，
    即 ``StepState = ContextFeatures + λ``（结构化特征、非文本 embedding，见附录）。
    """

    difficulty: float  # 难度指示（输入长度对数归一化）
    mode_single: float  # 模式·single
    mode_multi: float  # 模式·multi
    mode_tool: float  # 模式·tool
    step_index: float  # 步数·当前步 log1p
    step_total: float  # 步数·总步数 log1p
    number_scale: float  # 数字规模（数字字符量对数归一化）
    prev_correct: float  # 上一步对错：+1/-1/0

    def to_vector(self) -> list[float]:
        """按固定顺序导出为向量（与 ``FEATURE_DIM`` 一致）。"""
        return [
            self.difficulty,
            self.mode_single,
            self.mode_multi,
            self.mode_tool,
            self.step_index,
            self.step_total,
            self.number_scale,
            self.prev_correct,
        ]


def mode_of(benchmark: str) -> str:
    """benchmark 小写键名 → 模式；未知 benchmark 保守归 ``single``。"""
    return BENCHMARK_MODE.get(str(benchmark).lower(), MODE_SINGLE)


def _message_texts(messages: Sequence[Mapping[str, object]]) -> list[str]:
    """把 messages 的 ``content`` 拍平成字符串列表（多模态 part 只取文本段）。"""
    texts: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
    return texts


def _text_length(messages: Sequence[Mapping[str, object]]) -> int:
    return sum(len(t) for t in _message_texts(messages))


def _digit_count(messages: Sequence[Mapping[str, object]]) -> int:
    return sum(ch.isdigit() for t in _message_texts(messages) for ch in t)


def _prev_correct_value(prev_correct: bool | None) -> float:
    """上一步对错 → +1 / -1 / 0（None 或第一步默认 0）。"""
    if prev_correct is True:
        return 1.0
    if prev_correct is False:
        return -1.0
    return 0.0


def encode(
    record: Mapping[str, object],
    *,
    prev_correct: bool | None = None,
) -> ContextFeatures:
    """把一条 question_bank 记录编码成 ``ContextFeatures``。

    ``record`` 至少含 ``benchmark`` / ``messages``，可选 ``step_index`` /
    ``total_steps``（缺失按单步 1 处理）。``prev_correct`` 为上一（同实例、同模型）
    步的 correct；None 表示第一步或单步，按 0。

    注意：本函数只用 router-visible 上下文与步骤元数据，不读 gold tier。
    """
    benchmark = str(record.get("benchmark", "")).lower()
    messages = record.get("messages") or []
    if not isinstance(messages, list):
        messages = []

    mode = mode_of(benchmark)
    step_index = record.get("step_index")
    total_steps = record.get("total_steps")
    try:
        step_index_f = float(step_index) if step_index is not None else 1.0
    except (TypeError, ValueError):
        step_index_f = 1.0
    try:
        total_steps_f = float(total_steps) if total_steps is not None else 1.0
    except (TypeError, ValueError):
        total_steps_f = 1.0
    step_index_f = max(step_index_f, 1.0)
    total_steps_f = max(total_steps_f, 1.0)

    length = _text_length(messages)
    digits = _digit_count(messages)

    return ContextFeatures(
        difficulty=math.log1p(length) / math.log1p(_LEN_REF),
        mode_single=1.0 if mode == MODE_SINGLE else 0.0,
        mode_multi=1.0 if mode == MODE_MULTI else 0.0,
        mode_tool=1.0 if mode == MODE_TOOL else 0.0,
        step_index=math.log1p(step_index_f),
        step_total=math.log1p(total_steps_f),
        number_scale=math.log1p(digits) / math.log1p(_DIGIT_REF),
        prev_correct=_prev_correct_value(prev_correct),
    )
