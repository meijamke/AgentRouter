"""M1 v7 · 自建 benchmark：模式 × 难度，每步 GT。"""
from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass
class Subtask:
    question: str
    answer: str


@dataclass
class Task:
    task_id: str
    exec_type: str       # single / multi / tool
    difficulty: str      # easy / medium / hard
    steps: list          # List[Subtask]，每个子步骤都有 GT


class Benchmark:
    """生成 step 级任务：每道任务拆多个子步骤，每个子步骤有独立 GT。"""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _ranges(self, difficulty):
        if difficulty == "easy":
            return (1, 9), (1, 9), (2, 5)
        if difficulty == "medium":
            return (11, 99), (11, 99), (2, 9)
        return (100, 999), (100, 999), (3, 9)

    def sample_task(self, task_id: str) -> Task:
        exec_type = self.rng.choice(["single", "multi", "tool"])
        difficulty = self.rng.choice(["easy", "medium", "hard"])
        (a_lo, a_hi), (b_lo, b_hi), (c_lo, c_hi) = self._ranges(difficulty)
        a = self.rng.randint(a_lo, a_hi)
        b = self.rng.randint(b_lo, b_hi)
        c = self.rng.randint(c_lo, c_hi)

        steps = []
        if exec_type == "single":
            steps.append(Subtask(f"{a} + {b} = ?（只输出数字）", str(a + b)))
        elif exec_type == "multi":
            s1 = a + b
            steps.append(Subtask(f"先算 {a} + {b} = ?", str(s1)))
            steps.append(Subtask(f"上一步结果 × {c} = ?", str(s1 * c)))
            steps.append(Subtask(f"上一步结果是质数吗?（是/否）", "是" if self._is_prime(s1 * c) else "否"))
        else:  # tool
            steps.append(Subtask(f"用计算器计算 {a} × {b} = ?（只输出数字）", str(a * b)))
        return Task(task_id=task_id, exec_type=exec_type, difficulty=difficulty, steps=steps)

    @staticmethod
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        for i in range(2, int(n ** 0.5) + 1):
            if n % i == 0:
                return False
        return True