"""M1 v7 · 路由器：score 网络（learning to rank，纯模型排序）。"""
from __future__ import annotations
import torch
import torch.nn as nn

from config import MODELS, PROFILES

# 特征维度：上下文(4 占位) + 能力画像(4) + 速度(1)
CTX_DIM = 4
PROFILE_DIM = 4 + 1   # 能力(4) + 速度(1)
HIDDEN = 32


def context_features(state) -> torch.Tensor:
    """上下文 → 4 维占位特征（真实实现用 encoder）。"""
    return torch.tensor([0.0, 0.0, 0.0, state.lam], dtype=torch.float32)


def profile_features(model_id: str) -> torch.Tensor:
    """模型画像 → 5 维 [能力(4), 速度(1)]。"""
    p = PROFILES[model_id]
    return torch.tensor([*p.ability, p.speed], dtype=torch.float32)


class Router(nn.Module):
    """score(模型) = f(上下文, 模型画像)，一个结构体输入。"""

    def __init__(self, ctx_dim=CTX_DIM, profile_dim=PROFILE_DIM, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim + profile_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def score(self, state, model_id: str) -> torch.Tensor:
        ctx = context_features(state)
        prof = profile_features(model_id)
        x = torch.cat([ctx, prof])
        return self.net(x).squeeze(-1)   # scalar score

    def rank(self, state) -> list:
        """输出画像 id 排序（按 score 降序）。"""
        scores = {mid: self.score(state, mid).item() for mid in PROFILES}
        ranked = sorted(scores, key=scores.get, reverse=True)
        return ranked