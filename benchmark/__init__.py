"""AgentRouter M1 自建 benchmark（工单①）。

2 模式 × 3 难度：
- single：1 个子问题（每步独立 GT）
- multi ：3 个子问题依赖链（每步独立 GT）

所有 GT 由脚本从任务参数程序化计算得出，无任何人工标注；
加载与校验逻辑集中在 :func:`load_tasks` 与 :func:`verify_ground_truth`。
"""

from .tasks import (
    DIFFICULTIES,
    MODES,
    Step,
    Task,
    load_tasks,
    verify_ground_truth,
)
from .scoring import extract_answer, grade_step, grade_task, step_accuracy

__all__ = [
    "DIFFICULTIES",
    "MODES",
    "Step",
    "Task",
    "load_tasks",
    "verify_ground_truth",
    "extract_answer",
    "grade_step",
    "grade_task",
    "step_accuracy",
]
