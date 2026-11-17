"""答案抽取、判分与统计工具（工单①）。

模型的 raw 输出统一期望为「一行最终整数」，但判分要稳健处理常见噪声：
多余说明、Markdown 代码块、千分位逗号、``答案=…`` 等包装。抽取到整数后
与 step 的 GT 做精确比较。
"""

from __future__ import annotations

import re

from .tasks import Step, Task

def _normalize(text: str) -> str:
    """把 raw 输出规整为便于抽取最终整数的文本。"""
    if text is None:
        return ""
    text = str(text)
    # 去掉 Markdown 代码围栏与加粗，保留内容本身。
    text = re.sub(r"```[^\n]*\n?", "", text)
    text = text.replace("```", "").replace("**", "")
    # 去掉千分位逗号：仅当逗号两侧都是数字时视为分隔符。
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return text.strip()


def extract_answer(raw_output: str):
    """从模型 raw 输出抽取最终整数答案；无法确定时返回 ``None``。

    抽取策略：忽略行内/行尾解释文字与结尾标点，取文本中最后一个整数
    token（题目要求模型「只输出最终整数」，最后一个整数即最终答案）。
    """
    text = _normalize(raw_output)
    if not text:
        return None
    matches = re.findall(r"-?\d+", text)
    if not matches:
        return None
    return int(matches[-1])


def grade_step(raw_output: str, step: Step) -> bool:
    """判定模型对单个 step 的输出是否正确（与 GT 精确匹配）。"""
    value = extract_answer(raw_output)
    return value is not None and value == step.answer


def grade_task(raw_outputs: dict[int, str], task: Task) -> list[bool]:
    """返回每个 step 的判分结果（True/False）。"""
    return [grade_step(raw_outputs.get(step.index, ""), step) for step in task.steps]


def step_accuracy(raw_outputs: dict[int, str], task: Task) -> float:
    """一步到位的任务整体准确率 = 判对 step 数 / 总 step 数。"""
    results = grade_task(raw_outputs, task)
    if not results:
        return 0.0
    return sum(results) / len(results)