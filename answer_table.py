"""M1 v7 · 离线答案表：每步 GT + 实测延迟 + 模型速度（按模型建，不含设备）。"""
from __future__ import annotations
from benchmark import Task
from config import MODELS, W_Q, W_D
from device_env import execute_model


def _judge(output: str, gt: str) -> bool:
    """归一化判对错：字符串比对 + 数字容差比对。"""
    o = output.strip().replace(" ", "").replace(",", "")
    g = gt.strip().replace(" ", "").replace(",", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 1e-9
    except (ValueError, TypeError):
        return False


def _mock_correct(model, difficulty: str) -> bool:
    cap = max(model.ability)
    if difficulty == "easy":
        return cap >= 0.2
    if difficulty == "medium":
        return cap >= 0.6
    return cap >= 1.0


class AnswerTable:
    def __init__(self):
        # task_id -> step_idx -> model_id -> (correct, latency_ms, speed)
        self.table: dict = {}

    def build(self, tasks: list, mock: bool = False, verbose: bool = False):
        for task in tasks:
            self.table[task.task_id] = {}
            for si, subtask in enumerate(task.steps):
                self.table[task.task_id][si] = {}
                for m in MODELS:
                    if mock:
                        correct = _mock_correct(m, task.difficulty)
                        latency = m.speed * 10.0   # 速度=参数量，越大越慢
                    else:
                        out, latency = execute_model(m.profile_id, subtask.question)
                        correct = _judge(out, subtask.answer)
                    self.table[task.task_id][si][m.profile_id] = (correct, latency, m.speed)
                    if verbose:
                        print(f"  {task.task_id} step{si} {m.profile_id}: correct={correct} lat={latency:.0f}ms")

    def value(self, task_id: str, step_idx: int, model_id: str, w_q=W_Q, w_d=W_D) -> float:
        """训练用真实价值 V = w_q·correct − w_d·速度（速度=参数量，越小 V 越高）。"""
        correct, _latency, speed = self.table[task_id][step_idx][model_id]
        return w_q * correct - w_d * speed