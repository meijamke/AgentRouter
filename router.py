"""M1 v7 · 路由器：score 网络（learning to rank，纯模型排序）。"""
from __future__ import annotations
import torch
import torch.nn as nn

from config import PROFILES

CTX_DIM = 6        # context_encoder 输出维度
PROFILE_DIM = 6    # 能力(4) + 输入token/s(1) + 输出token/s(1)
HIDDEN = 32


def profile_features(model_id: str) -> torch.Tensor:
    """模型画像 → 6 维 [能力(4), 输入 token/s, 输出 token/s]。"""
    p = PROFILES[model_id]
    return torch.tensor([*p.ability, p.input_tps, p.output_tps], dtype=torch.float32)


class Router(nn.Module):
    """score(模型) = f(上下文特征, 模型画像特征)，一个网络。"""

    def __init__(self, ctx_dim=CTX_DIM, profile_dim=PROFILE_DIM, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ctx_dim + profile_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def score(self, context_vec, model_id: str) -> torch.Tensor:
        ctx = torch.tensor(context_vec, dtype=torch.float32)
        prof = profile_features(model_id)
        x = torch.cat([ctx, prof])
        return self.net(x).squeeze(-1)

    def rank(self, context_vec) -> list:
        """输出画像 id 排序（按 score 降序）。"""
        scores = {mid: self.score(context_vec, mid).item() for mid in PROFILES}
        return sorted(scores, key=scores.get, reverse=True)