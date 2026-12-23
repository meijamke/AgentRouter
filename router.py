"""score 网络（docs/M1-详细设计.md §4）：轻量 MLP，监督排序训练（工单⑤）。

- 输入 17 维 = 结构化上下文特征（:mod:`context_encoder`，8 维）+ 模型画像特征（8 维）
  + λ（延迟惩罚系数，1 维，见 M2-详细设计 §2.4）；
- 隐藏 128-128，输出 1 维；参数量 ≈1.9 万（``17*128 + 128*128 + 128`` 权重 + 偏置）；
- 前向在 CPU 上 ≈ 亚毫秒（见 :mod:`train` 的推理延迟验收）。

模型画像特征（8 维）：
  1. ``input_tps`` 对数归一化（``log1p ÷ log1p(参照值)``）
  2. ``output_tps`` 对数归一化（``log1p ÷ log1p(参照值)``）
  3. ``param_b`` 对数归一化（作规模/能力先验特征进排序，不作速度代理；速度由 tps 独立表达）
  4-8. 5 个 per-skill 能力分（:mod:`skill_eval`，缺观测 0.0）

λ（1 维，最后一位）：延迟惩罚系数，默认 1，换偏好免重训（faster→λ×2、accurate→λ÷2，
限 ``[LAMBDA_MIN, LAMBDA_MAX]``），见 :func:`adjust_lambda` / :func:`clamp_lambda`。

§7 的 ``RouteOutput``（画像 id 排序）无独立具名 dataclass，落地为 ``list[str]``——本模块
产出 score，由 :func:`train.predict_order` / :mod:`routing_eval` 按 score 降序排成画像 id 列表。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Mapping, Sequence

from torch import nn

from schema import ModelProfile
from skill_eval import SKILLS

CONTEXT_DIM = 8  # 与 context_encoder.FEATURE_DIM 一致
PROFILE_DIM = 8
LAMBDA_DIM = 1  # λ 延迟惩罚系数（M2-详细设计 §2.4）
INPUT_DIM = CONTEXT_DIM + PROFILE_DIM + LAMBDA_DIM  # 17

HIDDEN = 128  # 隐藏层宽度（128-128）

# λ 旋钮（延迟惩罚系数）的默认值与步进上下限（§2.4：限 [0.25, 4]）。
LAMBDA_DEFAULT = 1.0
LAMBDA_MIN = 0.25
LAMBDA_MAX = 4.0

# 复合路由的 λ 偏好（工单 M3.5-④）：质量优先 = accurate 下界（w_q 高 / w_d 低 → 复合档
# top-1）；延迟优先 = faster 上界（回落 single strong/medium）。默认取延迟优先（默认不走
# MoA）。普通单模型路由仍用 LAMBDA_DEFAULT=1.0（M2 §2.4「首轮不做偏好识别」）不受影响。
LAMBDA_QUALITY = LAMBDA_MIN  # 0.25
LAMBDA_LATENCY = LAMBDA_MAX  # 4.0
COMPOSITE_LAMBDA_DEFAULT = LAMBDA_LATENCY  # 默认延迟优先（默认不走 MoA）

# 画像特征归一化参考。
# tps 用 log1p 归一化：input_tps 与 output_tps 相差约两个数量级（实测 input 至 13715、output 15~176），
# 线性 ÷ 参照值会把 output_tps 压到近 0、并让 input_tps 随实测回填大幅越界（原 ÷1000 在 input_tps 约
# 467~550 时落在 [0,1]，实测已到 13715 量级 → 13.7 > 1）。log1p 压缩数量级、对占位值与实测回填都稳健。
_TPS_REF = 15000.0  # log1p(tps)/log1p(15000) → [0,1]（覆盖实测 input_tps 13715 量级）
_PARAM_REF = 1000.0  # log10(param_b+1)/log10(1000) → [0,1]


def profile_features(profile: ModelProfile, skills: Mapping[str, float]) -> list[float]:
    """模型画像 → 8 维画像特征向量（顺序见模块 docstring）。

    5 个 per-skill 能力分：以 ``skills``（skill_eval 的实时画像）为准，缺键时回退到
    画像自带的 ``profile.skills``——单模型画像默认为空（行为不变）；复合画像自带聚合后
    能力占位（见 :mod:`config`），从而当普通画像进排序（不改 score 网络结构）。
    """
    param_b = max(profile.param_b, 0.0)
    merged_skills = {**profile.skills, **skills}
    return [
        math.log1p(profile.input_tps) / math.log1p(_TPS_REF),
        math.log1p(profile.output_tps) / math.log1p(_TPS_REF),
        math.log10(param_b + 1.0) / math.log10(_PARAM_REF + 1.0),
        *(float(merged_skills.get(s, 0.0)) for s in SKILLS),
    ]


def clamp_lambda(lam: float) -> float:
    """λ 延迟惩罚系数夹到 ``[LAMBDA_MIN, LAMBDA_MAX]``（§2.4 防抖动边界）。"""
    return min(LAMBDA_MAX, max(LAMBDA_MIN, float(lam)))


def adjust_lambda(lam: float, preference: str | None) -> float:
    """把用户偏好归一化成 λ 步进（§2.4：faster→λ×2、accurate→λ÷2、none→不变）。

    ``preference`` 不区分大小写、容忍首尾空白；未知 / 空 / ``None`` 一律不变（不猜）。
    """
    pref = (preference or "").strip().lower()
    value = float(lam)
    if pref == "faster":
        return clamp_lambda(value * 2.0)
    if pref == "accurate":
        return clamp_lambda(value / 2.0)
    return clamp_lambda(value)


def with_lambda(features: Sequence[float], lam: float) -> list[float]:
    """把 ``context(8)+profile(8)`` 特征拼接上 λ 得到 17 维 score 网络输入。"""
    return [float(v) for v in features] + [clamp_lambda(lam)]


# ---- 决策时延预算（红线 10）----

# 超预算策略：``log`` = 记录后继续（返回 ``over_budget=True``，可审计）；``reject`` = 拒绝
# （抛 :class:`LatencyBudgetViolation`，端侧超时决策不继续往前传）。默认关闭（预算为 None）。
BUDGET_POLICY_LOG = "log"
BUDGET_POLICY_REJECT = "reject"


class LatencyBudgetViolation(RuntimeError):
    """score 前向超过时延预算且策略为 ``reject`` 时抛出（红线 10 硬预算拦截）。"""


@dataclass(frozen=True, slots=True)
class BudgetedForward:
    """一次带时延预算的 score 前向结果。

    - ``scores``：``(*)`` 标量 score（形如 ``ScoreNet(x)`` 的输出）；
    - ``elapsed_ms``：本次前向耗时（毫秒，单次计时，越界检测而非精度测量）；
    - ``over_budget``：是否超过 ``budget_ms``（预算关闭时恒 False）。
    """

    scores: object  # torch.Tensor：(*) 标量 score（不在此模块顶层引入张量类型）
    elapsed_ms: float
    over_budget: bool


def forward_with_budget(
    model,
    x,
    *,
    budget_ms: float | None = None,
    policy: str = BUDGET_POLICY_LOG,
) -> BudgetedForward:
    """端侧 score 前向 + 可选时延预算（**默认 ``budget_ms=None`` 关闭，不测时、不拦截**）。

    ``budget_ms`` 为决策时延预算（毫秒，红线 10 的端侧 ~1ms 口径）；单次前向超过时：

    - ``policy="log"``（默认）：返回 ``over_budget=True`` 供调用方记录/告警，分数照常可用；
    - ``policy="reject"``：抛 :class:`LatencyBudgetViolation`（拒绝把超时决策继续往前传，
      调用方可在上层降级）。

    ``budget_ms=None`` 时完全不计时，行为与直接 ``model(x)`` 一致（零开销、不破坏默认路径）。
    单次前向计时是「越界检测」而非精度测量——精度口径见 :func:`train.measure_forward_ms`。
    """
    if budget_ms is None:
        return BudgetedForward(scores=model(x), elapsed_ms=0.0, over_budget=False)
    start = time.perf_counter()
    scores = model(x)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    over_budget = elapsed_ms > float(budget_ms)
    if over_budget and policy == BUDGET_POLICY_REJECT:
        raise LatencyBudgetViolation(
            f"score 前向耗时 {elapsed_ms:.3f} ms 超过预算 {budget_ms:.3f} ms"
        )
    return BudgetedForward(scores=scores, elapsed_ms=elapsed_ms, over_budget=over_budget)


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
