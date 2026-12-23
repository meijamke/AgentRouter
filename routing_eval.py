"""工单⑦ TwinRouterBench 端到端路由评估（docs/M1-详细设计.md §9/§10）。

把已就绪的 ⑤ score 网络（:mod:`router` / :mod:`train`）、⑥c 实例选择层（:mod:`agent`）、
⑥b 模拟器（:mod:`device_env`）串成一条端到端路由流水线：

    context_encoder（任务特征）+ 模型画像 → router.ScoreNet 打分排序
      → agent.InstanceSelector 选设备（可用性过滤 / 折扣 / 锁）
      → device_env 模拟器执行（真实调云 API）

并做 M1 最终评估（全部离线可自动化，复用 :mod:`train` 的评测函数）：

1. **per-step 离线路由**：在 answer_table（mtrag/qmsum 共 338 前缀）上对每条 prefix
   跑「打分 → 实例选择」，记录「选中的模型」；correct 复用 ④b 已判的 verdicts，
   **不重跑 API**；
2. **端到端真跑**：``--e2e N`` 在首批 N 条前缀上走完整「打分 → 实例选择 → 执行」，
   真实调云 API 一次/条（验收口径）；
3. **§9 指标报告**：
   - NDCG vs V ≥ 0.9（复现 ⑤ 结果，多种子 ± 标准差）；
   - 分化占比 ≥ 30%（强对而弱错的前缀占比，复现）；
   - 端到端「路由选中模型」平均正确率 vs「全用最强模型」基线（含省延迟对照）；
   - score 前向 ≤ 1ms。

用法：``python -m routing_eval``（离线指标，不碰 API）；``python -m routing_eval --e2e 1``
（离线指标 + 真实端到端跑通 1 条前缀）。
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import torch

import config
import context_encoder
import router
import skill_eval
import train
from agent import Agent, InstanceSelector, Selection
from answer_table import AnswerTable
from context_encoder import ContextFeatures
from device_env import CloudModelExecutor, CloudRemoteChannel, StaticDeviceRegistry
from interfaces import ModelExecutor, RemoteChannel
from router import COMPOSITE_LAMBDA_DEFAULT, LAMBDA_DEFAULT, ScoreNet
from route_security import RoutingGuard
from scoring_pipeline import normalize_messages

_logger = logging.getLogger(__name__)

# 路由候选 = 三档模型画像（weak / medium / strong），与 train 的 GT 一致。
TIER_MODEL_IDS: tuple[str, ...] = tuple(p.id for p in config.MODEL_TIERS.values())
WEAK_ID: str = config.MODEL_TIERS["weak"].id
MEDIUM_ID: str = config.MODEL_TIERS["medium"].id
STRONG_ID: str = config.MODEL_TIERS["strong"].id

# 复合画像 id（工单 M3.5-④）：复合路由候选 = 三档 + 复合画像。
COMPOSITE_ID: str = config.MOA_ID
ALL_ROUTING_MODEL_IDS: tuple[str, ...] = TIER_MODEL_IDS + (COMPOSITE_ID,)


# ---------------------------------------------------------------- 上下文组装

def assemble_context(record: Mapping[str, object]) -> str:
    """把 router-visible 前缀（``messages``）拼成 M1 的 ``Context``（组装好的文本）。

    与 :func:`scoring_pipeline.normalize_messages` 一致地拍平多模态 / 空 content，
    逐条拼 ``role: content``，交给 :class:`device_env.CloudModelExecutor`（其内部再
    包成单条 user 消息）。
    """
    lines: list[str] = []
    for msg in normalize_messages(record.get("messages") or []):
        content = msg.get("content") or ""
        if content:
            lines.append(f"{msg.get('role', '')}: {content}")
    return "\n".join(lines)


def record_id(record: Mapping[str, object]) -> str:
    """prefix 键：优先记录自带 ``id``，回退 ``prefix_id``。"""
    for key in ("id", "prefix_id"):
        value = record.get(key)
        if value:
            return str(value)
    return "?"


# ---------------------------------------------------------------- 打分排序

def route_features(
    record: Mapping[str, object],
    model_ids: Sequence[str],
    skill_profile: Mapping[str, Mapping[str, float]],
    prev_correct: bool | None = None,
    lam: float = LAMBDA_DEFAULT,
) -> dict[str, list[float]]:
    """一条 prefix 上每个候选模型的 17 维特征 = 上下文特征(8) + 画像特征(8) + λ(1)。

    只用 router-visible 上下文与模型画像，不读 answer_table.correct（不泄漏标签）；
    ``lam`` 是 λ 延迟惩罚系数（§2.4，默认 1），作为 score 网络第 17 维输入。
    """
    ctx: ContextFeatures = context_encoder.encode(record, prev_correct=prev_correct)
    base = ctx.to_vector()
    features: dict[str, list[float]] = {}
    for model_id in model_ids:
        profile = router.profile_features(
            config.MODEL_PROFILES[model_id], skill_profile.get(model_id, {})
        )
        features[model_id] = base + profile + [lam]
    return features


def score_models(
    model: ScoreNet,
    record: Mapping[str, object],
    skill_profile: Mapping[str, Mapping[str, float]],
    model_ids: Sequence[str] | None = None,
    prev_correct: bool | None = None,
    lam: float = LAMBDA_DEFAULT,
    *,
    budget_ms: float | None = None,
    budget_policy: str = router.BUDGET_POLICY_LOG,
) -> tuple[list[str], dict[str, float]]:
    """score 打分：返回 ``(score 降序画像 id, {画像 id: score})``。

    :func:`rank_models` 只取排序；这里额外返回每档 score，供 M2 轨迹采集点记录
    「打分」步骤（router 输出，不含设备）。``lam`` 作为 score 网络第 17 维输入。

    ``budget_ms`` / ``budget_policy`` 为**可选**时延预算断言（红线 10，默认关闭不破坏）：
    端侧 score 前向超过 ``budget_ms`` 毫秒时，``log`` 记录告警后继续（分数照常可用）、
    ``reject`` 抛 :class:`router.LatencyBudgetViolation` 拒绝把超时决策继续往前传。
    """
    ids = list(model_ids) if model_ids is not None else list(TIER_MODEL_IDS)
    features = route_features(record, ids, skill_profile, prev_correct=prev_correct, lam=lam)
    x = torch.tensor([features[m] for m in ids], dtype=torch.float32)
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            result = router.forward_with_budget(
                model, x, budget_ms=budget_ms, policy=budget_policy
            )
            scores = result.scores
    finally:
        model.train(training)  # 打分不改变调用方的 train/eval 状态（ScoreNet 无 dropout/BN，但保留约定）
    if result.over_budget:
        _logger.warning(
            "score 前向超预算：%.3f ms > %.3f ms（policy=%s）",
            result.elapsed_ms,
            budget_ms,
            budget_policy,
        )
    scores_by_id = {ids[i]: float(scores[i].item()) for i in range(len(ids))}
    order = sorted(range(len(ids)), key=lambda i: -scores[i].item())
    return [ids[i] for i in order], scores_by_id


def rank_models(
    model: ScoreNet,
    record: Mapping[str, object],
    skill_profile: Mapping[str, Mapping[str, float]],
    model_ids: Sequence[str] | None = None,
    prev_correct: bool | None = None,
    lam: float = LAMBDA_DEFAULT,
) -> list[str]:
    """score 降序 → 画像 id 排序（router 输出，不含设备）。"""
    return score_models(model, record, skill_profile, model_ids, prev_correct, lam)[0]


# ---------------------------------------------------------------- 复合路由（M3.5-④）

def composite_skill_profile(
    skill_profile: Mapping[str, Mapping[str, float]],
    offset: float = config.MOA_COOP_GAIN_OFFSET,
) -> dict[str, float]:
    """复合画像的「能力内插」：聚合后 per-skill = 聚合者(strong) per-skill + 协作增益 offset。

    夹到 ``[0, 1]``（skill 正确率有界），使复合画像能力落在 score 训练分布（skill ∈ [0,1]）
    内；缺聚合者观测的 skill 回退到 offset（与 config 静态占位一致）。

    **待实测占位（红线）**：正 ``offset`` 预设 MoA 必有稳定协作增益，但该增益尚未实测回填，
    与「不预设稳定增益」红线有张力，仅作 M3.5-④ 落地占位。真实复合评测出来后，把实测的
    per-skill 正确率写进 ``skill_profile[COMPOSITE_ID]`` 即**回填入口**：本函数检测到
    ``skill_profile`` 已含复合画像实测值时直接采信，不再走 offset 内插。
    """
    measured = skill_profile.get(COMPOSITE_ID)
    if measured:
        return {s: float(measured.get(s, 0.0)) for s in skill_eval.SKILLS}

    aggregator_id = config.MODEL_PROFILES[COMPOSITE_ID].aggregator
    agg = skill_profile.get(aggregator_id, {})
    return {
        s: min(1.0, float(agg.get(s, 0.0)) + offset)
        for s in skill_eval.SKILLS
    }


def skill_profile_with_composite(
    skill_profile: Mapping[str, Mapping[str, float]],
) -> dict[str, Mapping[str, float]]:
    """把复合画像的插值能力挂进 skill_profile，供 :func:`route_features` 读取。"""
    return {**skill_profile, COMPOSITE_ID: composite_skill_profile(skill_profile)}


def rank_models_with_composite(
    model: ScoreNet,
    record: Mapping[str, object],
    skill_profile: Mapping[str, Mapping[str, float]],
    prev_correct: bool | None = None,
    *,
    lam: float = COMPOSITE_LAMBDA_DEFAULT,
) -> list[str]:
    """复合路由排序：三档 + 复合画像，λ 默认延迟优先（默认不走 MoA）。

    质量优先（λ=LAMBDA_QUALITY）→ 复合档 top-1；延迟优先（λ=LAMBDA_LATENCY，默认）→
    回落 single strong/medium。复用 :func:`rank_models`，复合画像能力由
    :func:`composite_skill_profile` 内插、速度由 config 连续映射（M3.5-④）。
    """
    return rank_models(
        model,
        record,
        skill_profile_with_composite(skill_profile),
        model_ids=ALL_ROUTING_MODEL_IDS,
        prev_correct=prev_correct,
        lam=lam,
    )


# ---------------------------------------------------------------- 路由结果

@dataclass(frozen=True, slots=True)
class RoutingResult:
    """一次路由的结果：打分排序 + 选中的模型/设备 + （可选）执行输出。"""

    prefix_id: str
    ranked: tuple[str, ...]  # score 降序的画像 id
    selected_model_id: str | None  # 选中的模型画像 id（上云/异常时 None）
    selected_device_id: str | None
    is_cloud: bool
    output: str | None = None  # 执行输出（离线评估为 None）
    latency_ms: float | None = None
    scores: Mapping[str, float] = field(default_factory=dict)  # 每档 score（打分步骤）


def route_models(
    model: ScoreNet,
    record: Mapping[str, object],
    skill_profile: Mapping[str, Mapping[str, float]],
    selector: InstanceSelector,
    prev_correct: bool | None = None,
    *,
    model_ids: Sequence[str] | None = None,
    lam: float = LAMBDA_DEFAULT,
    task_mode: str | None = None,
) -> RoutingResult:
    """打分 → 实例选择（**不执行**，不碰 API），记录「选中的模型」。

    per-step 离线评估走这条：选中的模型 correct 用 ④b verdicts 查，不重跑 API。
    ``model_ids`` 缺省为三档画像；离线评估可传评测集有 verdict 的候选子集。
    ``task_mode`` 为任务类型（single/multi/tool），缺省按 ``record["benchmark"]`` 推导，
    供实例选择层的设备能力隔离使用（未注入 ``capabilities`` 时不产生任何过滤）。
    """
    ranked, scores = score_models(
        model, record, skill_profile, prev_correct=prev_correct, model_ids=model_ids, lam=lam
    )
    mode = task_mode if task_mode is not None else context_encoder.mode_of(record.get("benchmark", ""))
    selection: Selection = selector.select(ranked, assemble_context(record), task_mode=mode)
    return RoutingResult(
        prefix_id=record_id(record),
        ranked=tuple(ranked),
        selected_model_id=selection.model_id,
        selected_device_id=selection.device_id,
        is_cloud=selection.is_cloud,
        scores=scores,
    )


def run_route(
    model: ScoreNet,
    record: Mapping[str, object],
    skill_profile: Mapping[str, Mapping[str, float]],
    selector: InstanceSelector,
    channel: RemoteChannel,
    executor: ModelExecutor,
    prev_correct: bool | None = None,
    *,
    model_ids: Sequence[str] | None = None,
    lam: float = LAMBDA_DEFAULT,
    query_guard: RoutingGuard | None = None,
    task_mode: str | None = None,
) -> RoutingResult:
    """端到端：打分 → 实例选择 → 执行（真实云 API）。

    打分排序后直接交给 :class:`agent.Agent` 真执行（M1 设备退化为同一批云模型，
    ``cloud`` 选择结果仍会由 agent 上云补首发问询）；``selected_*`` / ``is_cloud``
    用 :meth:`Agent.run` 返回的**实际执行** Selection 填充，换机/上云兜底时报告与
    实际执行一致（M4）。

    红线 8 安全（可选，默认关闭）：``query_guard`` 注入后由 agent 在放行前校验 query；
    ``task_mode``（缺省按 ``record["benchmark"]`` 推导）透传实例选择层做设备能力隔离。
    """
    ranked, scores = score_models(
        model, record, skill_profile, prev_correct=prev_correct, model_ids=model_ids, lam=lam
    )
    ctx = assemble_context(record)
    mode = task_mode if task_mode is not None else context_encoder.mode_of(record.get("benchmark", ""))
    selection, (output, latency) = Agent(
        selector, channel, executor, query_guard=query_guard
    ).run(ranked, ctx, task_mode=mode)
    return RoutingResult(
        prefix_id=record_id(record),
        ranked=tuple(ranked),
        selected_model_id=selection.model_id,
        selected_device_id=selection.device_id,
        is_cloud=selection.is_cloud,
        output=output,
        latency_ms=latency,
        scores=scores,
    )


# ---------------------------------------------------------------- §9 指标：分化

def per_model_correct_rates(answer_table: AnswerTable) -> dict[str, float]:
    """每个模型的整体正确率（只统计 correct 非 None 的条目，分母为判定数）。"""
    from collections import defaultdict

    total: dict[str, int] = defaultdict(int)
    correct: dict[str, int] = defaultdict(int)
    for models in answer_table.values():
        for model_id, entry in models.items():
            if entry.correct is None:
                continue
            total[model_id] += 1
            if entry.correct:
                correct[model_id] += 1
    return {m: correct[m] / total[m] for m in total if total[m] > 0}


def differentiation_rate(answer_table: AnswerTable) -> float:
    """分化任务占比 = 「weak 错 且 strong 对」的前缀占比（**落地简化口径**，非 §9 集合口径）。

    §1 / §9 的原始口径是**集合**口径：弱模型整体正确率 < 0.6 且强模型整体正确率 ≥ 0.9
    的任务占比（在一批任务上聚合成两个比例再比较）。本函数是 per-前缀的**二值简化**：
    弱模型答错（该前缀弱正确率 0 < 0.6）且强模型答对（该前缀强正确率 1 ≥ 0.9）即计入，
    占 weak/strong 均已被判定的前缀比例。二者在单前缀上等价，但聚合后的数值可与集合口径
    不同（例如弱模型各前缀分散对错时，二值口径会高估「弱整体 <0.6」的那批），使用时须
    理解这是「可随时离线验的落地近似」，不是 §9 的集合口径复现。
    """
    n = 0
    differentiated = 0
    for models in answer_table.values():
        weak = models.get(WEAK_ID)
        strong = models.get(STRONG_ID)
        if weak is None or strong is None:
            continue
        if weak.correct is None or strong.correct is None:
            continue
        n += 1
        if (not weak.correct) and strong.correct:
            differentiated += 1
    return differentiated / n if n else float("nan")


# ---------------------------------------------------------------- 评测集对比

@dataclass(frozen=True, slots=True)
class RoutedVsStrong:
    """「路由选中模型」vs「全用最强模型」在评测集上的正确率 + 处理时延。"""

    n_prefixes: int
    routed_correct_rate: float
    strong_correct_rate: float  # 配对子集：路由选中也有 verdict 的那批前缀上的强正确率
    strong_correct_rate_full: float  # 全量强基线：所有 strong 有 verdict 的前缀（真正「全用最强」）
    routed_latency_s: float  # 处理时延估算均值（input/input_tps + output/output_tps）
    strong_latency_s: float

    @property
    def latency_savings_s(self) -> float:
        """省延迟 = 全用最强 − 路由（正 = 路由更快）。"""
        return self.strong_latency_s - self.routed_latency_s


def evaluate_routed_vs_strong(
    model: ScoreNet,
    test_queries: Sequence[train.Query],
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    skill_profile: Mapping[str, Mapping[str, float]],
) -> RoutedVsStrong:
    """在评测集（held-out 前缀）上比较路由 vs 全用最强。

    对每条 prefix 跑「打分 → 实例选择」记录选中模型（``route_models``，走
    InstanceSelector；不碰 API），correct 与时延均查 answer_table（④b verdicts）。
    """
    selector = InstanceSelector(StaticDeviceRegistry())
    routed_corrects: list[bool] = []
    strong_corrects: list[bool] = []
    strong_corrects_full: list[bool] = []
    routed_lat: list[float] = []
    strong_lat: list[float] = []

    for q in test_queries:
        record = records.get(q.prefix_id)
        if record is None:
            continue
        strong_entry = answer_table.get(q.prefix_id, {}).get(STRONG_ID)
        if strong_entry is None or strong_entry.correct is None:
            continue  # 强模型未判定 → 无基线，跳过
        # 全量强基线：与路由是否选中无关，只要 strong 有 verdict 就计入。
        strong_corrects_full.append(bool(strong_entry.correct))

        selector.reset()  # 每条 prefix 是一个新请求：清掉上一前缀的锁/失败集合
        result = route_models(
            model, record, skill_profile, selector, model_ids=q.model_ids
        )
        selected = result.selected_model_id
        if selected is None:
            continue
        sel_entry = answer_table.get(q.prefix_id, {}).get(selected)
        if sel_entry is None or sel_entry.correct is None:
            continue

        routed_corrects.append(bool(sel_entry.correct))
        strong_corrects.append(bool(strong_entry.correct))
        routed_lat.append(train.compute_delay(sel_entry, config.MODEL_PROFILES[selected]))
        strong_lat.append(train.compute_delay(strong_entry, config.MODEL_PROFILES[STRONG_ID]))

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    return RoutedVsStrong(
        n_prefixes=len(routed_corrects),
        routed_correct_rate=_mean([1.0 if c else 0.0 for c in routed_corrects]),
        strong_correct_rate=_mean([1.0 if c else 0.0 for c in strong_corrects]),
        strong_correct_rate_full=_mean([1.0 if c else 0.0 for c in strong_corrects_full]),
        routed_latency_s=_mean(routed_lat),
        strong_latency_s=_mean(strong_lat),
    )


@dataclass(frozen=True, slots=True)
class TierBaseline:
    """单档「全用某模型」的离线基线：正确率 + 处理时延估算均值。"""

    model_id: str
    correct_rate: float
    latency_s: float
    n_prefixes: int


def evaluate_tier_baseline(
    model_id: str,
    prefix_ids: Sequence[str],
    answer_table: AnswerTable,
) -> TierBaseline:
    """固定用 ``model_id`` 一档跑全部 ``prefix_ids`` 的正确率 + 处理时延（离线）。

    只统计该档 ``correct`` 非 None 的 prefix；时延用 :func:`train.compute_delay` 估算
    （与路由口径一致），**不碰 API**。供 w_d 扫描（:mod:`probe_wd`）对照 medium/strong
    单档基线使用。
    """
    profile = config.MODEL_PROFILES[model_id]
    corrects: list[bool] = []
    lats: list[float] = []
    for pid in prefix_ids:
        entry = answer_table.get(pid, {}).get(model_id)
        if entry is None or entry.correct is None:
            continue
        corrects.append(bool(entry.correct))
        lats.append(train.compute_delay(entry, profile))

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    return TierBaseline(
        model_id=model_id,
        correct_rate=_mean([1.0 if c else 0.0 for c in corrects]),
        latency_s=_mean(lats),
        n_prefixes=len(corrects),
    )


# ---------------------------------------------------------------- 单种子评测

@dataclass(frozen=True, slots=True)
class RoutingSeedResult:
    """单次种子的评测结果（NDCG + 路由 vs 强基线）。"""

    seed: int
    train_queries: int
    test_queries: int
    model_ndcg: float
    quality_ndcg: float
    speed_ndcg: float
    routed_correct_rate: float
    strong_correct_rate: float
    strong_correct_rate_full: float
    routed_latency_s: float
    strong_latency_s: float
    latency_savings_s: float


def evaluate_routing_seed(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    *,
    seed: int,
    train_frac: float = train.DEFAULT_TRAIN_FRAC,
    epochs: int = train.DEFAULT_EPOCHS,
    lr: float = train.DEFAULT_LR,
    w_q: float = train.W_Q,
    w_d: float = train.W_D,
) -> RoutingSeedResult:
    """单次种子：划分 → 训 train（画像只用 train）→ 测 test（NDCG + 路由 vs 强基线）。

    复用 :mod:`train` 的划分 / 建 query / 训练 / 预测 / NDCG 函数；在 held-out test
    前缀上额外用 :func:`evaluate_routed_vs_strong` 测「路由选中模型」正确率 vs 强基线。
    """
    prefix_ids = [pid for pid, models in answer_table.items() if len(models) >= 2]
    train_ids, test_ids = train.split_prefixes(prefix_ids, seed, train_frac)

    train_table = {p: answer_table[p] for p in train_ids}
    benchmark_of = {p: records[p].get("benchmark", "") for p in records if p in answer_table}
    skill_profile = skill_eval.build_skill_profile(train_table, benchmark_of)

    train_queries = [
        q for q in train.build_queries(train_table, records, skill_profile, w_q, w_d)
        if q.prefix_id in train_ids
    ]
    model = train.train_score_net(train_queries, epochs=epochs, lr=lr, seed=seed)

    test_table = {p: answer_table[p] for p in test_ids}
    test_queries = [
        q for q in train.build_queries(test_table, records, skill_profile, w_q, w_d)
        if q.prefix_id in test_ids
    ]

    model_orders = [train.predict_order(model, q) for q in test_queries]
    quality_orders = [train.quality_only_order(q, skill_profile) for q in test_queries]
    speed_orders = [train.speed_only_order(q) for q in test_queries]

    def _mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    cmp = evaluate_routed_vs_strong(
        model, test_queries, answer_table, records, skill_profile
    )

    return RoutingSeedResult(
        seed=seed,
        train_queries=len(train_queries),
        test_queries=len(test_queries),
        model_ndcg=_mean([train.ndcg(o, q.values) for o, q in zip(model_orders, test_queries)]),
        quality_ndcg=_mean([train.ndcg(o, q.values) for o, q in zip(quality_orders, test_queries)]),
        speed_ndcg=_mean([train.ndcg(o, q.values) for o, q in zip(speed_orders, test_queries)]),
        routed_correct_rate=cmp.routed_correct_rate,
        strong_correct_rate=cmp.strong_correct_rate,
        strong_correct_rate_full=cmp.strong_correct_rate_full,
        routed_latency_s=cmp.routed_latency_s,
        strong_latency_s=cmp.strong_latency_s,
        latency_savings_s=cmp.latency_savings_s,
    )


# ---------------------------------------------------------------- CLI

def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """多种子均值 ± **样本**标准差（委托 :func:`train.mean_std`，÷(n−1) 口径）。"""
    return train.mean_std(values)


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m routing_eval",
        description="工单⑦ TwinRouterBench 端到端路由评估（打分→实例选择→执行 + §9 指标）。",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4", help="逗号分隔的随机种子（多种子 + 标准差）。")
    parser.add_argument("--epochs", type=int, default=train.DEFAULT_EPOCHS, help="训练轮数。")
    parser.add_argument("--lr", type=float, default=train.DEFAULT_LR, help="Adam 学习率。")
    parser.add_argument("--train-frac", type=float, default=train.DEFAULT_TRAIN_FRAC, help="held-out 训练占比。")
    parser.add_argument("--w-q", type=float, default=train.W_Q, help="质量权重 w_q。")
    parser.add_argument("--w-d", type=float, default=train.W_D, help="时延权重 w_d。")
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录。")
    parser.add_argument(
        "--e2e",
        type=int,
        default=None,
        help="在首批 N 条（mtrag/qmsum）前缀上真实端到端跑「打分→选设备→执行」（真实 API 一次/条）。",
    )
    parser.add_argument("--save", default=None, help="保存训练好的模型 state_dict（最后一个种子）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    print(f"answer_table 前缀数 : {len(answer_table)}")
    judged = sum(
        1 for models in answer_table.values()
        if any(e.correct is not None for e in models.values())
    )
    print(f"含 correct 非 None 前缀数 : {judged}")

    # ---- §9 指标（多种子）----
    results: list[RoutingSeedResult] = []
    for seed in seeds:
        r = evaluate_routing_seed(
            answer_table,
            records,
            seed=seed,
            train_frac=args.train_frac,
            epochs=args.epochs,
            lr=args.lr,
            w_q=args.w_q,
            w_d=args.w_d,
        )
        results.append(r)
        print(
            f"seed {seed}: train={r.train_queries} test={r.test_queries} "
            f"NDCG(model/quality/speed)={r.model_ndcg:.4f}/{r.quality_ndcg:.4f}/{r.speed_ndcg:.4f} "
            f"routed={r.routed_correct_rate:.4f} strong(full/paired)={r.strong_correct_rate_full:.4f}/{r.strong_correct_rate:.4f}"
        )

    model_ndcg_m, model_ndcg_s = _mean_std([r.model_ndcg for r in results])
    quality_ndcg_m, quality_ndcg_s = _mean_std([r.quality_ndcg for r in results])
    speed_ndcg_m, speed_ndcg_s = _mean_std([r.speed_ndcg for r in results])
    routed_m, routed_s = _mean_std([r.routed_correct_rate for r in results])
    strong_m, strong_s = _mean_std([r.strong_correct_rate for r in results])
    strong_full_m, strong_full_s = _mean_std([r.strong_correct_rate_full for r in results])
    routed_lat_m, _ = _mean_std([r.routed_latency_s for r in results])
    strong_lat_m, _ = _mean_std([r.strong_latency_s for r in results])

    print("\n===== §9 汇总（mean ± std，多 seed）=====")
    print(f"NDCG vs V        : model={_fmt(model_ndcg_m, model_ndcg_s)}  "
          f"quality-only={_fmt(quality_ndcg_m, quality_ndcg_s)}  "
          f"speed-only={_fmt(speed_ndcg_m, speed_ndcg_s)}")
    print(f"路由选中模型正确率 : {_fmt(routed_m, routed_s)}   "
          f"全用最强模型正确率 : {_fmt(strong_full_m, strong_full_s)}"
          f"（配对子集 {_fmt(strong_m, strong_s)}）")
    print(f"处理时延估算(秒)   : routed={routed_lat_m:.3f}  strong={strong_lat_m:.3f}  "
          f"省延迟={strong_lat_m - routed_lat_m:.3f}")

    # ---- 分化占比 + 各模型正确率（全局，不随种子变）----
    print("\n===== 数据分化 =====")
    diff = differentiation_rate(answer_table)
    print(f"分化任务占比（weak 错且 strong 对）: {diff:.4f}（≥ 30% 达标）")
    for model_id, rate in sorted(per_model_correct_rates(answer_table).items()):
        print(f"  正确率 {model_id}: {rate:.4f}")

    # ---- score 前向 ≤ 1ms ----
    full_benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    full_profile = skill_eval.build_skill_profile(answer_table, full_benchmark_of)
    sample_queries = train.build_queries(answer_table, records, full_profile)
    probe_model = train.train_score_net(sample_queries, epochs=args.epochs, lr=args.lr, seed=seeds[0])
    print(f"\nscore 网络参数    : {router.count_parameters(probe_model)}（≈1.9 万）")
    print(f"score 前向(CPU)   : {train.measure_forward_ms(probe_model):.3f} ms（≤ 1ms 达标线）")

    if args.save:
        torch.save(probe_model.state_dict(), args.save)
        print(f"模型已保存        : {args.save}")

    # ---- 端到端真跑（真实 API）----
    if args.e2e is not None and args.e2e > 0:
        print("\n===== 端到端真跑（真实云 API）=====")
        # 用 judged 前缀（mtrag/qmsum）做端到端演示，取首批 N 条。
        judged_prefixes = sorted(
            pid for pid, models in answer_table.items()
            if any(e.correct is not None for e in models.values())
        )
        selector = InstanceSelector(StaticDeviceRegistry())
        executor = CloudModelExecutor()
        channel = CloudRemoteChannel(executor=executor)
        for pid in judged_prefixes[: args.e2e]:
            result = run_route(
                probe_model, records[pid], full_profile, selector, channel, executor
            )
            print(
                f"[{pid}] ranked={list(result.ranked)} → "
                f"selected={result.selected_model_id} device={result.selected_device_id} "
                f"latency={result.latency_ms:.0f}ms output_len={len(result.output or '')}"
            )

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())