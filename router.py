"""score 网络（docs/M1-详细设计.md §4）：轻量 MLP，监督排序训练（工单⑤）。

- 输入 16 维 = 结构化上下文特征（:mod:`context_encoder`，8 维）+ 模型画像特征（8 维）；
- 隐藏 128-128，输出 1 维；参数量 ≈1.9 万（``16*128 + 128*128 + 128`` 权重 + 偏置）；
- 前向在 CPU 上 ≈ 亚毫秒（见 :mod:`train` 的推理延迟验收）。

模型画像特征（8 维）：
  1. ``input_tps`` 归一化（÷100）
  2. ``output_tps`` 归一化（÷100）
  3. ``param_b`` 对数归一化（仅内存预估，不作速度代理）
  4-8. 5 个 per-skill 能力分（:mod:`skill_eval`，缺观测 0.0）
"""

from __future__ import annotations

import math
from typing import Mapping

from torch import nn

from schema import ModelProfile
from skill_eval import SKILLS

CONTEXT_DIM = 8  # 与 context_encoder.FEATURE_DIM 一致
PROFILE_DIM = 8
INPUT_DIM = CONTEXT_DIM + PROFILE_DIM  # 16

HIDDEN = 128  # 隐藏层宽度（128-128）

# 画像特征归一化参考。
_TPS_REF = 1000.0  # token/s ÷1000 → [0,1]（当前实测 input_tps 约 467~550）
_PARAM_REF = 1000.0  # log10(param_b+1)/log10(1000) → [0,1]


def profile_features(profile: ModelProfile, skills: Mapping[str, float]) -> list[float]:
    """模型画像 → 8 维画像特征向量（顺序见模块 docstring）。"""
    param_b = max(profile.param_b, 0.0)
    return [
        profile.input_tps / _TPS_REF,
        profile.output_tps / _TPS_REF,
        math.log10(param_b + 1.0) / math.log10(_PARAM_REF + 1.0),
        *(float(skills.get(s, 0.0)) for s in SKILLS),
    ]


class ScoreNet(nn.Module):
    """轻量 MLP：``INPUT_DIM → 128 → 128 → 1``，ReLU 激活，输出标量 score。"""

    def __init__(self, input_dim: int = INPUT_DIM, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):  # noqa: ANN001 - torch 张量，不注类型
        """``x``: ``(*, INPUT_DIM)`` → ``(*)`` 标量 score。"""
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """返回模型可训练参数总数（验收口径 ≈1.9 万）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
