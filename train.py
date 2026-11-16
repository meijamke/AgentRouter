"""M1 v7 · 训练：监督排序（learning to rank，pairwise ranking loss，不用 RL）。"""
from __future__ import annotations
import torch

from answer_table import AnswerTable
from context_encoder import context_features
from config import MODELS
from router import Router


def train_router(router: Router, table: AnswerTable, tasks: list,
                 epochs: int = 30, lr: float = 1e-2, verbose: bool = True):
    """pairwise ranking loss：让 score 排序 ≈ 真实价值 V 排序（每步有独立上下文）。"""
    opt = torch.optim.Adam(router.parameters(), lr=lr)

    # 构造训练对：(task, step_idx, ctx_vec, id_i, id_j)，V_i > V_j
    pairs = []
    for task in tasks:
        for si in range(len(task.steps)):
            ctx = context_features(task, si)
            vals = {m.profile_id: table.value(task.task_id, si, m.profile_id) for m in MODELS}
            ids = list(vals.keys())
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j and vals[ids[i]] > vals[ids[j]]:
                        pairs.append((ctx, ids[i], ids[j]))

    for ep in range(epochs):
        total, n = 0.0, 0
        for ctx, id_i, id_j in pairs:
            s_i = router.score(ctx, id_i)
            s_j = router.score(ctx, id_j)
            loss = torch.log1p(torch.exp(s_j - s_i))   # 希望 s_i > s_j
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); n += 1
        if verbose:
            print(f"  epoch {ep}: loss={total/max(n,1):.4f}")
    return router