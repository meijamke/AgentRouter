"""M1 v7 · 离线答案表：每步 GT + 模型速度（按模型建，不含设备）。"""
from __future__ import annotations
from benchmark import Task
from config import MODELS, W_Q, W_D


def _mock_correct(model, difficulty: str) -> bool:
    """mock 弱强分化：weak 只对 easy，medium 对 easy/medium，strong 全对。"""
    cap = max(model.ability)   # 简化：取能力向量最大值当"能力档"
    if difficulty == "easy":
        return cap >= 0.2
    if difficulty == "medium":
        return cap >= 0.6
    return cap >= 1.0          # hard 仅 strong


class AnswerTable:
    def __init__(self):
        # task_id -> step_idx -> model_id -> (correct, speed)
        self.table: dict = {}

    def build(self, tasks: list):
        for task in tasks:
            self.table[task.task_id] = {}
            for si in range(len(task.steps)):
                self.table[task.task_id][si] = {}
                for m in MODELS:
                    correct = _mock_correct(m, task.difficulty)
                    self.table[task.task_id][si][m.profile_id] = (correct, m.speed)

    def value(self, task_id: str, step_idx: int, model_id: str, w_q=W_Q, w_d=W_D) -> float:
        """真实价值 V = w_q·correct − w_d·速度（速度=参数量，越小 V 越高）。"""
        correct, speed = self.table[task_id][step_idx][model_id]
        return w_q * correct - w_d * speed