"""M1 v7 · 上下文编码器：从任务提取难度特征（让路由器感知"任务难易→选强/弱模型"）。"""
from __future__ import annotations
import re


def context_features(task, step_idx: int, lam: float = 0.5) -> list:
    """提取 task 的难度特征向量。

    对算术 benchmark：难度 = 数字规模（位数）+ 执行类型 + 步骤数。
    """
    q = task.steps[step_idx].question
    nums = [int(x) for x in re.findall(r"\d+", q)]
    max_num = max(nums) if nums else 0

    # 数字规模（log10 归一化到 [0,1]，log10(1000)=3）
    import math
    magnitude = (math.log10(max_num + 1) / 3.0) if max_num > 0 else 0.0
    magnitude = min(max(magnitude, 0.0), 1.0)

    # 执行类型 one-hot
    exec_map = {"single": [1, 0, 0], "multi": [0, 1, 0], "tool": [0, 0, 1]}
    exec_vec = exec_map.get(task.exec_type, [0, 0, 0])

    # 步骤数归一化
    num_steps = min(len(task.steps), 6) / 6.0

    return [magnitude, num_steps, *exec_vec, lam]   # 6 维