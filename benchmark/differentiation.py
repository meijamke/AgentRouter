"""分化统计与本地 mock 模型（工单①）。

分化统计按 docs/M1-详细设计.md §1 定义：

- 对每道任务，分别计算弱/强模型在每个 step 上的正确率；
- 「分化任务」= 弱模型正确率 < 0.6 且 强模型正确率 ≥ 0.9；
- 输出各 (mode × difficulty) 单元的分化占比，并给出总体占比。

``MockModel`` 是确定性本地模型，用于在没有真实 API 密钥时验证试跑脚本的
统计口径与输出格式；真实 API 调用由 ``probe_differentiation.py`` 提供，
密钥一律从环境变量读取（AGENTS.md 约定）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .scoring import grade_task, step_accuracy
from .tasks import Step, Task

_WEAK_STEP_RATE = {
    # (cliff, mode) → 弱模型单步正确率（中/难与 multi 依赖链明显偏低）。
    ("easy", "single"): 0.95,
    ("easy", "multi"): 0.80,
    ("medium", "single"): 0.60,
    ("medium", "multi"): 0.45,
    ("hard", "single"): 0.40,
    ("hard", "multi"): 0.30,
}
_STRONG_STEP_RATE = 0.98  # 强模型在自建算术/推理题上单步正确率很高。


@dataclass
class ModelResult:
    """一道任务上一个模型的分步作答与整体准确率。"""

    task_id: str
    mode: str
    cliff: str
    accuracy: float
    step_results: list[bool]


def evaluate_task(task: Task, answer_fn) -> ModelResult:
    """用 ``answer_fn(step) -> raw_output`` 对一道任务打分。"""
    raw: dict[int, str] = {}
    for step in task.steps:
        raw[step.index] = answer_fn(step)
    step_results = grade_task(raw, task)
    acc = step_accuracy(raw, task)
    return ModelResult(task.task_id, task.mode, task.cliff, acc, step_results)


def evaluate_model(tasks: list[Task], answer_fn) -> list[ModelResult]:
    return [evaluate_task(t, answer_fn) for t in tasks]


def is_differentiating(weak: ModelResult, strong: ModelResult) -> bool:
    """弱 < 0.6 且 强 ≥ 0.9 的分化任务判定。"""
    return weak.accuracy < 0.6 and strong.accuracy >= 0.9


def differentiation_stats(tasks: list[Task], weak_results, strong_results) -> dict:
    """汇总 2 模式 × 3 难度的分化统计。"""
    by_key: dict[tuple, dict] = {}
    for t, w, s in zip(tasks, weak_results, strong_results):
        key = (t.mode, t.cliff)
        cell = by_key.setdefault(key, {"total": 0, "diff": 0})
        cell["total"] += 1
        cell["diff"] += 1 if is_differentiating(w, s) else 0

    stats = {"cells": {}, "total_tasks": len(tasks), "diff_tasks": 0, "diff_ratio": 0.0}
    for mode in ("single", "multi"):
        for cliff in ("easy", "medium", "hard"):
            cell = by_key.get((mode, cliff), {"total": 0, "diff": 0})
            ratio = (cell["diff"] / cell["total"]) if cell["total"] else 0.0
            stats["cells"][f"{mode}/{cliff}"] = {
                "total": cell["total"],
                "diff": cell["diff"],
                "ratio": ratio,
            }
    total = stats["total_tasks"]
    diff = sum(c["diff"] for c in by_key.values())
    stats["diff_tasks"] = diff
    stats["diff_ratio"] = diff / total if total else 0.0
    return stats


class MockModel:
    """确定性本地 mock：模拟弱/强模型的正确率分化。

    弱模型对 medium/hard 与 multi 依赖链正确率明显更低；强模型几乎全对。
    仅用于无密钥时验证试跑脚本口径，不参与验收的模型语义。
    """

    def __init__(self, tier: str, seed: int = 7):
        if tier not in ("weak", "strong"):
            raise ValueError(f"未知档位: {tier!r}")
        self.tier = tier
        import random

        self._rng = random.Random(seed)

    def answer(self, step: Step) -> str:
        if self.tier == "strong":
            rate = _STRONG_STEP_RATE
        else:
            rate = _WEAK_STEP_RATE[(step.cliff, step.mode)]
        if self._rng.random() < rate:
            return str(step.answer)
        # 错误时输出一个与 GT 不同的整数，模拟算错。
        return str(step.answer + 1 + self._rng.randint(1, 10))


def run_mock(tasks: list[Task]) -> dict:
    """用 mock 弱/强模型跑一遍分化统计，返回完整 stats。"""
    weak = MockModel("weak")
    strong = MockModel("strong")
    weak_results = evaluate_model(tasks, weak.answer)
    strong_results = evaluate_model(tasks, strong.answer)
    return differentiation_stats(tasks, weak_results, strong_results)