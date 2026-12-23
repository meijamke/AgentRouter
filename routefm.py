"""M2 RouteFM 行为观测画像 routefm.py（docs/M2-详细设计.md §2.3，工单 M2-④）。

M1 的 SkillEval 画像是「离线跑 benchmark 得到的静态 per-skill 正确率」，开放域新模型/
新域没有 benchmark 就接不进来。RouteFM 把它升级成「行为观测动态构造的能力画像」：
**匿名候选 + 行为观测**——不喂模型名/厂商/参数量，只喂

    B_m = {(题目向量, 质量分, 归一化成本)}

端到端压成 ``L=24`` 个潜在能力 token（:class:`RouteFMEncoder` 输出的 ``cap_embed``），
新模型跑 ``K=8`` 条观测即可接入（少样本跨域，2609.37362）。

- 输入：匿名候选的行为观测 B_m（题目向量 = router-visible 8 维结构化上下文特征
  :func:`context_encoder.encode`；质量分 = ④b verdicts 的 ``correct``；归一化成本 =
  组内 min-max(处理时延估算 = ``input_tokens/input_tps + output_tokens/output_tps``)）；
- 处理：每条观测 → 行为 token，``L=24`` 个可学习 latent slot 对 ``K`` 条行为 token 做
  交叉注意力（induced set attention，支持变长 K），端到端压成 ``cap_embed``；
- 输出：``cap_embed``（形状 ``(L, D)``）；:class:`RouteFMProfile` 再把它降维成固定维
  「画像特征」向量（默认 ``PROFILE_DIM=8``），**接口兼容** M1 的 score 网络画像槽
  （``context(8) + profile(8)`` 为画像槽，再拼 λ(1) 得 ``router.INPUT_DIM(17)``），
  替换 M1 的静态 per-skill 画像。

约束与守弱边界（自审里写清）：

- **成本观测口径 = 端侧 tokens/tps**：把 RouteFM 的归一化成本 ĉ 换成「归一化处理时延」
  （端侧金钱成本=0，成本退化为延迟），时延用 ``input_tokens/input_tps +
  output_tokens/output_tps`` 估算（与 :func:`train.compute_delay` 的 §7 口径一致）；
  **不用** runs 实测 ``latency_ms``（云侧 latency_ms 网络主导、不代表端侧、不进 V，附录）；
- 只做**可运行骨架**：编码器权重随机初始化、**训练未接线**（RouteFM 画像更新 / 编码器
  权重训练是 M2-⑤ online_update 的后续待办，本工单只修口径），``cap_embed`` 结构合法、
  可被 score 网络消费，但不保证排名有用；
- 归一化口径 = 组内 min-max（骨架选择，M2-⑤ 可再调）；
- **严禁 mock**：真实运行走 :mod:`train` 的 answer_table（runs.jsonl 实测 tokens +
  verdicts.jsonl 真实质量分），只读不新调 API；单测用合成观测验编码器纯逻辑（无 API）；
- RouteFM 是单步路由（非多步 MDP）；8 条带标观测的冷启动成本在端侧是真实难题；
  优势只在观测很少时（K=8），观测充足后 ≈ 基线。

用法：``python -m routefm --model <model_id> --n-obs 8``（读真实 runs/verdicts，
取 8 条真实观测构造匿名 cap_embed + 画像特征）。
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import context_encoder

# ---- 超参（§2.3：L=24 个潜在能力 token；token 维 D、画像特征维 PROFILE_DIM 是骨架选择）
L_TOKEN = 24          # 潜在能力 token 数（cap_embed 的第 0 维）
TOKEN_DIM = 16        # 每个潜在能力 token 的维度（cap_embed 的第 1 维）
PROFILE_DIM = 8       # 画像特征向量维度（== router.PROFILE_DIM，接口兼容 score 网络）
OBS_DIM = context_encoder.FEATURE_DIM + 2  # 题目向量(8) + 质量分(1) + 归一化成本(1)

# 少样本接入的最少观测数（RouteFM K=8；CLI 与验收用它）。
DEFAULT_MIN_OBS = 8


# ---------------------------------------------------------------- 行为观测 schema

@dataclass(frozen=True, slots=True)
class BehaviorObservation:
    """一次匿名行为观测（B_m 的一个元素）。

    - ``question_vec``：题目向量（router-visible 8 维结构化上下文特征，无标签泄漏）；
    - ``quality``：质量分（verdicts 的 ``correct`` → 1.0/0.0，可扩展为 [0,1] 软标）；
    - ``delay``：处理时延估算（秒）= ``input_tokens/input_tps + output_tokens/output_tps``
      （端侧 tokens/tps 口径，与 :func:`train.compute_delay` 一致；作来源留证，供子集重归一化）；
    - ``delay_norm``：归一化成本（组内 min-max → [0,1]，相对值非金钱）。

    **匿名约束**：本 dataclass 只有可观测行为，**不含**模型名 / 厂商 / 参数量 / 静态
    tps——避免把静态先验泄进编码器；``model_id`` 只作为外部映射的键，不进观测向量。
    ``delay`` 是 tps 已「除入」的单标量成本，不暴露 ``input_tps``/``output_tps`` 本身。
    """

    question_vec: tuple[float, ...]
    quality: float
    delay: float
    delay_norm: float


def normalize_delay(delays: Sequence[float]) -> tuple[float, ...]:
    """组内 min-max 归一化成本（处理时延）→ [0,1]（0=最快，1=最慢，与质量-时延帕累托方向一致）。

    退化情形（组内 max==min，如 8 条全同一时延）→ 全 0（无相对差异，中性）。
    """
    values = [float(x) for x in delays]
    if not values:
        return ()  # 空序列前置守卫：避免 min() ValueError
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return (0.0,) * len(values)
    return tuple((v - lo) / (hi - lo) for v in values)


def renormalize_observations(
    observations: Sequence[BehaviorObservation],
) -> list[BehaviorObservation]:
    """在给定观测子集**内部**重做成本 min-max 归一化。

    用于少样本接入：新模型只有 K 条观测，归一化就应只基于这 K 条（而非其全部历史）。
    """
    norms = normalize_delay([o.delay for o in observations])
    return [
        BehaviorObservation(o.question_vec, o.quality, o.delay, n)
        for o, n in zip(observations, norms)
    ]


def observations_to_tensor(
    observations: Sequence[BehaviorObservation],
) -> torch.Tensor:
    """把 B_m 拍成 ``(K, OBS_DIM)`` 张量：每行 = 题目向量 ‖ 质量分 ‖ 归一化成本。

    匿名性：本函数只读 ``question_vec / quality / delay_norm`` 三个行为字段，
    **不读也不存在**身份字段。
    """
    if not observations:
        raise ValueError("行为观测为空，无法构造 cap_embed")
    q_dim = len(observations[0].question_vec)
    if q_dim != context_encoder.FEATURE_DIM:
        raise ValueError(f"题目向量维度应为 {context_encoder.FEATURE_DIM}，实际 {q_dim}")
    rows = [
        list(o.question_vec) + [float(o.quality), float(o.delay_norm)]
        for o in observations
    ]
    return torch.tensor(rows, dtype=torch.float32)


# ---------------------------------------------------------------- 真实观测构造

def build_observations(
    answer_table: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[BehaviorObservation]]:
    """从真实答案表（runs 实测 tokens + verdicts 质量分）+ question_bank 构造各模型行为观测。

    - ``question_vec`` = :func:`context_encoder.encode(record).to_vector()`（router-visible，
      不读 gold tier / correct，不泄标签）；
    - ``quality`` = ``correct`` 非 None 时 1.0/0.0（None = 执行型未判定，跳过）；
    - ``delay`` = 处理时延估算 ``input_tokens/input_tps + output_tokens/output_tps``
      （端侧 tokens/tps 口径，与 :func:`train.compute_delay` 一致；**不读** runs 实测
      ``latency_ms``——云侧 latency_ms 网络主导、不代表端侧、不进 V）；``delay_norm`` =
      组内 min-max。

    返回 ``{model_id: [BehaviorObservation...]}``；**观测本身匿名**（不含 model_id，
    ``delay`` 只存 tps 除入后的单标量成本）。前缀按 id 排序遍历，保证观测顺序确定、可复现。
    """
    raw: dict[str, list[tuple[tuple[float, ...], float, float]]] = defaultdict(list)
    for prefix_id in sorted(answer_table):
        record = records.get(prefix_id)
        if record is None:
            continue
        try:
            qvec = tuple(context_encoder.encode(record).to_vector())
        except Exception:  # noqa: BLE001 - 缺 benchmark/messages 的记录直接跳过，不中断整批
            continue
        for model_id, entry in answer_table[prefix_id].items():
            if entry.correct is None:
                continue  # 执行型未判定 → 无质量分，跳过（与 skill_eval 口径一致）
            profile = config.MODEL_PROFILES.get(model_id)
            if profile is None:
                continue  # 未注册画像 → 无 tps 可估时延，跳过（不混入 latency_ms 冒充）
            quality = 1.0 if entry.correct else 0.0
            delay = (
                entry.input_tokens / profile.input_tps
                + entry.output_tokens / profile.output_tps
            )
            raw[model_id].append((qvec, delay, quality))

    observations: dict[str, list[BehaviorObservation]] = {}
    for model_id, entries in raw.items():
        norms = normalize_delay([e[1] for e in entries])
        observations[model_id] = [
            BehaviorObservation(qvec, quality, delay, norm)
            for (qvec, delay, quality), norm in zip(entries, norms)
        ]
    return observations


# ---------------------------------------------------------------- 编码器（cap_embed）

class RouteFMEncoder(nn.Module):
    """把 B_m = {(题目向量, 质量分, 归一化成本)} 端到端压成 ``L=24`` 个潜在能力 token。

    结构（induced set attention，支持变长 K，K=8 少样本 / 全量皆可）：

    1. 每条观测 → 行为 token（``obs_dim → token_dim → token_dim`` MLP）；
    2. ``L`` 个可学习 latent slot 作为 query，对 ``K`` 条行为 token 做单头缩放点积
       交叉注意力（query 由 latent 线性投影，key/value 由行为 token 投影）；
    3. 残差 + LayerNorm + FFN → ``cap_embed``，形状 ``(L, token_dim)``。

    权重随机初始化（骨架；**训练尚未接线**——RouteFM 画像更新 / 编码器权重训练是 M2-⑤
    online_update 的后续待办，本工单只修口径）。
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        token_dim: int = TOKEN_DIM,
        n_tokens: int = L_TOKEN,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.token_dim = token_dim
        self.n_tokens = n_tokens

        self.behavior_proj = nn.Sequential(
            nn.Linear(obs_dim, token_dim),
            nn.ReLU(),
            nn.Linear(token_dim, token_dim),
        )
        self.latent = nn.Parameter(torch.randn(n_tokens, token_dim) * 0.02)
        self.q_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.k_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.v_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Linear(4 * token_dim, token_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """``obs``: ``(K, obs_dim)`` → ``cap_embed``: ``(n_tokens, token_dim)``。"""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        behavior = self.behavior_proj(obs)          # (K, D)
        q = self.q_proj(self.latent)                # (L, D)
        k = self.k_proj(behavior)                   # (K, D)
        v = self.v_proj(behavior)                   # (K, D)
        scale = self.token_dim ** -0.5
        attn = F.softmax(q @ k.transpose(-2, -1) * scale, dim=-1)  # (L, K)
        tokens = self.latent + attn @ v             # 残差 (L, D)
        tokens = self.norm1(tokens)
        tokens = tokens + self.ffn(tokens)          # (L, D)
        return self.norm2(tokens)


def build_cap_embed(
    observations: Sequence[BehaviorObservation],
    *,
    encoder: RouteFMEncoder | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """B_m → ``cap_embed``（形状 ``(L_TOKEN, TOKEN_DIM)``，行为观测构造的能力画像）。

    - ``encoder`` 缺省时新建（随机初始化骨架，训练未接线，见模块 docstring）；
      ``seed`` 给定则先 ``torch.manual_seed``，保证真实运行可复现；
    - 前向用 ``no_grad``（画像构造是前向计算，不训练）。
    """
    if seed is not None:
        torch.manual_seed(seed)
    enc = encoder if encoder is not None else RouteFMEncoder()
    enc.eval()
    x = observations_to_tensor(observations)
    with torch.no_grad():
        return enc(x).detach()


def cap_embed_is_valid(cap_embed: torch.Tensor, n_tokens: int = L_TOKEN) -> bool:
    """cap_embed 合法性：形状 ``(n_tokens, D)``、有限、非全零。"""
    return (
        isinstance(cap_embed, torch.Tensor)
        and cap_embed.ndim == 2
        and cap_embed.shape[0] == n_tokens
        and bool(torch.isfinite(cap_embed).all())
        and bool((cap_embed != 0).any())
    )


# ---------------------------------------------------------------- 画像特征适配（接口兼容）

class RouteFMProfile(nn.Module):
    """cap_embed 构造 + 画像特征降维，端到端「行为观测 → score 网络画像槽」。

    ``profile_features(observations)`` 返回固定 ``PROFILE_DIM`` 维向量，替换 M1 的静态
    per-skill 画像：``context(8) + profile(8)`` 为画像槽，再拼 λ(1) 得
    ``router.INPUT_DIM(17)``，score 网络无需改画像槽即可消费（接口兼容）。
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        token_dim: int = TOKEN_DIM,
        n_tokens: int = L_TOKEN,
        out_dim: int = PROFILE_DIM,
    ) -> None:
        super().__init__()
        self.encoder = RouteFMEncoder(obs_dim=obs_dim, token_dim=token_dim, n_tokens=n_tokens)
        # 平均池化 L 个 latent token → 再线性投影到 out_dim（骨架选择，M2-⑤ 可换注意力池化）。
        self.reducer = nn.Linear(token_dim, out_dim)

    def cap_embed(self, observations: Sequence[BehaviorObservation]) -> torch.Tensor:
        """B_m → cap_embed（``(L_TOKEN, TOKEN_DIM)``）。"""
        return build_cap_embed(observations, encoder=self.encoder)

    def profile_features(self, observations: Sequence[BehaviorObservation]) -> list[float]:
        """B_m → 固定 ``PROFILE_DIM`` 维画像特征（接口兼容 score 网络画像槽）。"""
        cap = self.cap_embed(observations)
        self.eval()
        with torch.no_grad():
            out = self.reducer(cap.mean(dim=0))
        return [float(v) for v in out]


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m routefm",
        description="M2 RouteFM 行为观测画像：读真实 runs/verdicts，取 K 条真实观测构造匿名 cap_embed。",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="候选模型画像 id（缺省逐个打印全部候选；模拟新模型接入时指定其一）。",
    )
    parser.add_argument(
        "--n-obs",
        type=int,
        default=DEFAULT_MIN_OBS,
        help=f"少样本接入观测数 K（默认 {DEFAULT_MIN_OBS}；RouteFM K=8）。",
    )
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录。")
    parser.add_argument("--seed", type=int, default=0, help="编码器随机种子（默认 0，可复现）。")
    parser.add_argument("--save", default=None, help="把 cap_embed 张量保存为 .pt（可选）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要读 answer_table（train → torch/scoring_pipeline）。
    import train

    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)
    all_obs = build_observations(answer_table, records)

    model_ids = [args.model] if args.model else sorted(all_obs)
    n_obs = max(1, args.n_obs)

    print(f"answer_table 前缀数 : {len(answer_table)}")
    print(f"行为观测候选模型数  : {len(all_obs)}")
    print(f"少样本接入观测数 K  : {n_obs}")
    print()

    for model_id in model_ids:
        obs = all_obs.get(model_id, [])
        print(f"===== 模型 {model_id} =====")
        print(f"可用真实观测数      : {len(obs)}（verdicts 质量分 + tokens/tps 处理时延）")
        if len(obs) < n_obs:
            print(f"观测不足 {n_obs} 条，无法演示少样本接入（需真实 verdicts/runs 补齐）")
            continue
        # 模拟「新模型只有 K 条观测」：取前 K 条并在其内部重新归一化成本（不借用其余历史）。
        subset = renormalize_observations(obs[:n_obs])
        torch.manual_seed(args.seed)
        profile_model = RouteFMProfile()
        cap_embed = profile_model.cap_embed(subset)
        profile = profile_model.profile_features(subset)

        legal = cap_embed_is_valid(cap_embed)
        print(f"cap_embed 形状      : {tuple(cap_embed.shape)}（L={cap_embed.shape[0]}, D={cap_embed.shape[1]}）")
        print(f"cap_embed 合法      : {legal}（有限且非全零）")
        print(f"画像特征维          : {len(profile)}（接口兼容 score 网络画像槽）")
        print(f"画像特征            : [{', '.join(f'{v:.4f}' for v in profile)}]")
        if args.save and args.model:
            torch.save(cap_embed, args.save)
            print(f"cap_embed 已保存    : {args.save}")
        print()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
