"""M1 v7 · 训练：监督排序（learning to rank，ranking loss，不用 RL）。"""
from __future__ import annotations
import torch
import torch.nn as nn

from answer_table import AnswerTable
from router import Router
from schema import StepState
from config import MODELS, W_Q, W_D


def train_router(router: Router, table: AnswerTable, tasks: list,
                 epochs: int = 20, lr: float = 1e-2, verbose: bool = True):
    """pairwise ranking loss：让 score 排序 ≈ 真实价值 V 排序。"""
    opt = torch.optim.Adam(router.parameters(), lr=lr)

    # 构造训练对：每个 (task, step, 模型对 i,j)，若 V_i > V_j 则希望 score_i > score_j
    pairs = []
    for task in tasks:
        for si in range(len(task.steps)):
            vals = {m.profile_id: table.value(task.task_id, si, m.profile_id) for m in MODELS}
            ids = list(vals.keys())
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j and vals[ids[i]] > vals[ids[j]]:
                        pairs.append((task, si, ids[i], ids[j]))

    state = StepState(context=task_context_str(tasks[0]))  # 占位上下文
    for ep in range(epochs):
        total, n = 0.0, 0
        for task, si, id_i, id_j in pairs:
            s_i = router.score(state, id_i)
            s_j = router.score(state, id_j)
            # pairwise hinge/softmax loss
            loss = torch.log1p(torch.exp(s_j - s_i))   # 希望 s_i > s_j
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); n += 1
        if verbose:
            print(f"  epoch {ep}: loss={total/max(n,1):.4f}")
    return router


def task_context_str(task) -> str:
    """占位：真实实现用 agent 组装的完整上下文。"""
    return task.steps[0].question if task.steps else ""