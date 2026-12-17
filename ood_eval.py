"""M3-⑨ OOD 泛化评测 harness（docs/M3-详细设计.md §5⑨、工单 M3-⑨）。

在**训练分布外**验「路由不退化（不差于『全用最强』基线）且显著优于随机」。训练分布是
TwinRouterBench 的 mtrag/qmsum 338 前缀（M1 训练口径，见 docs/详细开发工单.md §0）；OOD
评测集 = TwinRouterBench 632 执行型（swebench/bfcl/pinchbench）+ 更多开源数据集（自选
GSM8K 起，可扩展）+ 真实设备新分布（由 operator 在设备上采数）。

本 harness 只负责三件事（约束：**只写评测 harness + 指标脚本**，真实设备路由 + 采数由
operator 在设备上跑，本模块不调真实 API、不伪造结果）：

1. **组装 OOD 评测集**：632 执行型（:mod:`twinrouterbench` 已有加载器，按 workload 过滤）
   + 自选开源数据集加载器（:class:`ExtraDataset` 注册表，内置 GSM8K 适配 + 确定性判分）；
2. **correct 判定规则（M3-⑧ 摸底口径）**：能执行 → 执行验证判 correct；不能执行 →
   「正确上云」也算正确路由（端侧不可执行是客观生产场景，不是待修障碍）。落为纯函数
   :func:`apply_correct_rule`；
3. **指标 + 显著性**：路由 vs「全用最强」基线（不退化：路由正确率 ≥ 基线正确率，
   配 McNemar 配对检验）；路由 vs 随机（显著优于：精确 Poisson-binomial 检验，无 RNG）。

---------------------------- operator 采数 JSONL 格式（一行一条） ----------------------------

    {
      "record_id": "swebench__django__django-11163",
      "benchmark": "swebench",            # swebench | bfcl | pinchbench | gsm8k | <其他开源集>
      "edge_executable": false,           # M3-⑧ 摸底：端侧能否执行此任务
      "routed_to_cloud": true,            # 路由决策：是否上云
      "routed_outcome": true,             # 路由选中目标的执行/判分结果（true/false/null=未判）
      "strong_outcome": true,             # 「全用最强」基线（jiuwen 27B）的最终结果
      "candidate_outcomes": {             # 随机基线：每档端侧候选单独跑的结果（null=未采）
          "weak": false, "medium": false, "strong": true
      },
      "routed_latency_ms": 1150.0,        # 可选：路由处理时延
      "strong_latency_ms": 880.0          # 可选：全用最强处理时延
    }

字段语义：
- ``edge_executable``：M3-⑧ 摸底结论（端侧整体能否执行该代码/工具类任务）。这是客观
  生产事实，不是待修障碍——false 时该任务就是「上云边界场景」。
- ``routed_to_cloud``：路由器的决策（true=上云；false=留在端侧某档）。
- ``routed_outcome``：路由器选中目标**实际**跑出的结果（执行验证 / 参考答案 / LLM judge
  的 bool；未判填 null）。端侧不可执行却硬发端侧时，operator 记 false（客观失败）。
- ``strong_outcome``：「全用最强」基准管线的最终结果（端侧能执行则 jiuwen 27B 本地结果；
  端侧不能执行则其自然上云兜底结果）。
- ``candidate_outcomes``：随机基线——三档端侧候选**各自**跑这条任务的结果（null=未采）。
  随机基线 = 对每条评测记录在 weak/medium/strong 里均匀随机挑一档去跑（无上云兜底）的
  期望正确率；路由带了「正确上云」语义，应显著优于它。**三档未采齐（任一档为 null）的
  记录不参与随机基线**（缺档会把期望退化成确定性分布，显著性虚高/虚低）。

用法：

.. code-block:: bash

    python -m ood_eval --inspect                    # 只列 OOD 评测集组成（不碰设备数据）
    python -m ood_eval --runs ood_runs.jsonl        # 读 operator 采数，算指标 + 显著性
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------- OOD 评测集口径

# TwinRouterBench 632 执行型 = swebench + bfcl + pinchbench（相对 mtrag/qmsum 338 训练
# 前缀是训练分布外；docs/详细开发工单.md §0：训练只用 mtrag/qmsum 338，632 执行型并入
# M3 OOD）。
EXECUTION_BENCHMARKS: tuple[str, ...] = ("swebench", "bfcl", "pinchbench")

# 632 执行型前缀数（970 总前缀 − 338 训练前缀）——验收口径。
EXPECTED_EXECUTION_PREFIX = 632

# 随机基线的候选档位（与 config.MODEL_TIERS 的 weak/medium/strong 对应）。
TIERS: tuple[str, ...] = ("weak", "medium", "strong")

# 显著性阈值（「显著优于随机」的默认 α）。
DEFAULT_ALPHA = 0.05

# 「显著优于随机」判定所需的最少三档齐记录数（code-review M6：单条/过少样本无法确立
# Poisson-binomial 显著性，会虚高；低于此数只报「证据不足」，不判「显著优于随机」）。
MIN_RANDOM_RECORDS = 2


# ---------------------------------------------------------------- correct 判定规则（M3-⑧）

def apply_correct_rule(
    *,
    edge_executable: bool,
    routed_to_cloud: bool,
    routed_outcome: bool | None,
    strong_outcome: bool | None,
) -> bool | None:
    """M3-⑧ correct 判定规则：一条评测记录 + 路由决策 → 路由管线的有效正确性。

    - **端侧能执行**（``edge_executable=True``）→ 用执行验证结果 ``routed_outcome``
      （正常跨分布泛化口径，operator 已按执行/参考/judge 得出 bool；未判返回 None）；
    - **端侧不能执行**（``edge_executable=False``）→「上云边界场景」：
        - 路由正确上云（``routed_to_cloud=True``）→ 上云结果 == 全用最强基线结果
          ``strong_outcome``（云侧判分口径相同）；
        - 路由误判端侧可执行（``routed_to_cloud=False``）→ 客观失败 ``False``
          （端侧没有执行条件，硬发端侧即路由错误）。
    """
    if edge_executable:
        return routed_outcome
    # 上云边界场景：正确上云算正确路由，云侧结果沿用全用最强基线。
    if routed_to_cloud:
        return strong_outcome
    return False


def routing_decision_correct(*, edge_executable: bool, routed_to_cloud: bool) -> bool | None:
    """「正确上行」口径下的路由**决策**是否正确（与最终答案质量无关）。

    - 端侧能执行：决策正确性由执行结果 + 代价共同衡量，此处不设二值，返回 ``None``；
    - 端侧不能执行：正确行为是识别「此任务端侧不可执行」并上云 → 返回 ``routed_to_cloud``。
    """
    if edge_executable:
        return None
    return routed_to_cloud


# ---------------------------------------------------------------- 采数记录

@dataclass(frozen=True, slots=True)
class OodRunRecord:
    """operator 采数的一条 OOD 评测记录（对应上方的 JSONL 格式）。

    ``candidate_outcomes`` 键为 tier（weak/medium/strong），值为 ``bool | None``。
    """

    record_id: str
    benchmark: str
    edge_executable: bool
    routed_to_cloud: bool
    routed_outcome: bool | None
    strong_outcome: bool | None
    candidate_outcomes: Mapping[str, bool | None] = field(default_factory=dict)
    routed_latency_ms: float | None = None
    strong_latency_ms: float | None = None

    @property
    def effective_correct(self) -> bool | None:
        """路由管线的有效正确性（apply_correct_rule 的封装）。"""
        return apply_correct_rule(
            edge_executable=self.edge_executable,
            routed_to_cloud=self.routed_to_cloud,
            routed_outcome=self.routed_outcome,
            strong_outcome=self.strong_outcome,
        )


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"字段 {field_name!r} 必须是布尔值，得到 {value!r}")
    return value


def _optional_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"字段 {field_name!r} 必须是布尔值或 null，得到 {value!r}")
    return value


def normalize_record(row: Mapping[str, Any]) -> OodRunRecord:
    """把一行采数 JSON 对象校验并规范化为 :class:`OodRunRecord`（字段缺失/类型错抛错）。"""
    record_id = str(row.get("record_id") or "").strip()
    if not record_id:
        raise ValueError("缺 record_id")
    benchmark = str(row.get("benchmark") or "").strip()
    if not benchmark:
        raise ValueError(f"{record_id}: 缺 benchmark")

    candidates: dict[str, bool | None] = {}
    for tier in TIERS:
        if tier in (row.get("candidate_outcomes") or {}):
            candidates[tier] = _optional_bool(row["candidate_outcomes"][tier], tier)

    def latency_from(key: str) -> float | None:
        value = row.get(key)
        if value is None:
            return None
        try:
            latency = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{record_id}: 字段 {key!r} 必须是非负数值，得到 {value!r}"
            ) from exc
        if not math.isfinite(latency) or latency < 0:
            raise ValueError(
                f"{record_id}: 字段 {key!r} 必须是非负数值，得到 {value!r}（NaN/Inf/负值非法）"
            )
        return latency

    return OodRunRecord(
        record_id=record_id,
        benchmark=benchmark,
        edge_executable=_require_bool(row.get("edge_executable"), "edge_executable"),
        routed_to_cloud=_require_bool(row.get("routed_to_cloud"), "routed_to_cloud"),
        routed_outcome=_optional_bool(row.get("routed_outcome"), "routed_outcome"),
        strong_outcome=_optional_bool(row.get("strong_outcome"), "strong_outcome"),
        candidate_outcomes=candidates,
        routed_latency_ms=latency_from("routed_latency_ms"),
        strong_latency_ms=latency_from("strong_latency_ms"),
    )


def load_run_records(path: Path | str) -> list[OodRunRecord]:
    """逐行读 operator 采数的 JSONL（缺失文件抛错；空行跳过）。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 OOD 采数文件：{path}")
    records: list[OodRunRecord] = []
    with path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} 顶层必须是 JSON 对象")
            records.append(normalize_record(row))
    return records


# ---------------------------------------------------------------- 指标

@dataclass(frozen=True, slots=True)
class OodMetrics:
    """一次 OOD 评测集的汇总指标（全部为确定性计算，可单测）。"""

    n_records: int
    n_executable: int                       # 端侧可执行条数
    n_cloud_boundary: int                   # 上云边界场景条数（端侧不可执行）
    # 正确率（均在同一 comparable 子集上计算，保证三口径可公平对比）
    n_comparable: int
    # 有效correct+强基线齐、但三档候选未采齐而被随机基线剔除的记录数（口径样本数差异）。
    n_incomplete_candidates: int
    routed_rate: float | None               # 路由管线有效正确率
    strong_rate: float | None               # 全用最强基线的正确率
    random_rate: float | None               # 随机基线期望正确率
    # 差异与显著性
    delta_vs_strong: float | None           # routed − strong（≥0 即不退化）
    mcnemar_statistic: float | None         # 路由 vs 强基线 McNemar 统计量
    mcnemar_p: float | None                 # 配对显著性 p 值
    routed_wins: int                        # 路由对、强基线错的配对条数
    strong_wins: int                        # 强基线对、路由错的配对条数
    delta_vs_random: float | None           # routed − random
    random_p: float | None                  # P(随机 ≥ 路由)——精确 Poisson-binomial
    # 上云边界场景的路由决策正确率（M3-⑧「正确上云」）
    cloud_boundary_decision_rate: float | None
    # 时延（可选字段，缺省时为 None）
    routed_latency_mean_ms: float | None
    strong_latency_mean_ms: float | None

    @property
    def not_degraded(self) -> bool:
        """不退化：路由正确率不差于全用最强基线（delta ≥ −ε，ε 吸收浮点误差）。"""
        return self.delta_vs_strong is not None and self.delta_vs_strong >= -1e-9

    @property
    def better_than_random(self) -> bool:
        """显著优于随机：三档齐样本数足够、精确检验 p < α 且 Δ > 0。

        ``n_comparable < MIN_RANDOM_RECORDS`` 时样本不足，判 False（保守，避免单条
        /过少样本的 Poisson-binomial 显著性虚高——code-review M6）。
        """
        return (
            self.random_p is not None
            and self.delta_vs_random is not None
            and self.n_comparable >= MIN_RANDOM_RECORDS
            and self.random_p < DEFAULT_ALPHA
            and self.delta_vs_random > 1e-9
        )


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _mean_optional_floats(values: Iterable[float | None]) -> float | None:
    xs = [v for v in values if v is not None]
    return _mean(xs)


def _has_complete_candidates(record: OodRunRecord) -> bool:
    """三档候选（weak/medium/strong）是否**全部**非 null（随机基线可算的充分条件）。

    code-review M6：随机基线口径 = 三档里均匀随机挑一档的期望正确率，缺任一档都会把
    期望退化成确定性分布；只有三档齐的记录才参与随机基线。
    """
    return all(record.candidate_outcomes.get(tier) is not None for tier in TIERS)


def compute_ood_metrics(records: Sequence[OodRunRecord]) -> OodMetrics:
    """在 operator 采数上算全部 OOD 指标 + 显著性（纯函数，无网络无 RNG）。

    三个正确率口径在**同一 comparable 子集**上计算：该子集 = 记录满足
    ``effective_correct`` 非 None、``strong_outcome`` 非 None、且三档候选
    ``candidate_outcomes``（weak/medium/strong）**全部**非 null（随机基线口径）。
    三档不齐的记录不进 comparable，但计数记入 ``n_incomplete_candidates``，供
    operator 观察样本数口径差异。
    """
    n_executable = sum(1 for r in records if r.edge_executable)
    n_cloud_boundary = sum(1 for r in records if not r.edge_executable)

    boundary_decisions = [
        r for r in records if not r.edge_executable
    ]
    boundary_decision_rate = _mean(
        [1.0 if r.routed_to_cloud else 0.0 for r in boundary_decisions]
    )

    comparable: list[OodRunRecord] = []
    n_incomplete_candidates = 0
    for r in records:
        if r.effective_correct is None or r.strong_outcome is None:
            continue
        if not _has_complete_candidates(r):
            n_incomplete_candidates += 1
            continue
        comparable.append(r)

    routed_corrects = [r.effective_correct for r in comparable]  # type: ignore[misc]
    strong_corrects = [r.strong_outcome for r in comparable]      # type: ignore[misc]
    routed_rate = _mean([1.0 if c else 0.0 for c in routed_corrects])
    strong_rate = _mean([1.0 if c else 0.0 for c in strong_corrects])

    # 随机基线：每条记录在 weak/medium/strong 里均匀随机挑一档的期望正确率。
    # comparable 已保证三档齐，分母固定为 len(TIERS)（不再把未采档位剔出分母）。
    random_probs = [
        sum(1.0 if r.candidate_outcomes[tier] else 0.0 for tier in TIERS) / len(TIERS)
        for r in comparable
    ]
    random_rate = _mean(random_probs)

    delta_vs_strong = (routed_rate - strong_rate) if (routed_rate is not None and strong_rate is not None) else None
    delta_vs_random = (routed_rate - random_rate) if (routed_rate is not None and random_rate is not None) else None

    mcnemar = mcnemar_paired(routed_corrects, strong_corrects)
    routed_wins = mcnemar.discordant_ab
    strong_wins = mcnemar.discordant_ba

    n_routed_correct = int(sum(1.0 if c else 0.0 for c in routed_corrects))
    random_p = poisson_binomial_prob_at_least(random_probs, n_routed_correct)

    return OodMetrics(
        n_records=len(records),
        n_executable=n_executable,
        n_cloud_boundary=n_cloud_boundary,
        n_comparable=len(comparable),
        n_incomplete_candidates=n_incomplete_candidates,
        routed_rate=routed_rate,
        strong_rate=strong_rate,
        random_rate=random_rate,
        delta_vs_strong=delta_vs_strong,
        mcnemar_statistic=mcnemar.statistic,
        mcnemar_p=mcnemar.p_value,
        routed_wins=routed_wins,
        strong_wins=strong_wins,
        delta_vs_random=delta_vs_random,
        random_p=random_p,
        cloud_boundary_decision_rate=boundary_decision_rate,
        routed_latency_mean_ms=_mean_optional_floats(r.routed_latency_ms for r in records),
        strong_latency_mean_ms=_mean_optional_floats(r.strong_latency_ms for r in records),
    )


# ---------------------------------------------------------------- 显著性检验

@dataclass(frozen=True, slots=True)
class McNemarResult:
    """McNemar 配对检验结果（两条管线在同一批记录上的配对二值结果）。"""

    discordant_ab: int   # a 对 b 错
    discordant_ba: int   # a 错 b 对
    statistic: float     # 连续校正后的卡方统计量
    p_value: float       # 双侧 p 值


def mcnemar_paired(
    a_correct: Sequence[bool | None],
    b_correct: Sequence[bool | None],
) -> McNemarResult:
    """两条管线配对结果的 McNemar 检验（discordant 对上的双侧检验，连续校正）。

    只看两头判定都非 None 的配对。discordant 对为 0 时统计量 0、p=1（无差异证据）。
    """
    discordant_ab = 0  # a 对 b 错
    discordant_ba = 0  # a 错 b 对
    for ac, bc in zip(a_correct, b_correct):
        if ac is None or bc is None:
            continue
        if ac and not bc:
            discordant_ab += 1
        elif not ac and bc:
            discordant_ba += 1
    total = discordant_ab + discordant_ba
    if total == 0:
        return McNemarResult(discordant_ab=0, discordant_ba=0, statistic=0.0, p_value=1.0)
    statistic = (abs(discordant_ab - discordant_ba) - 1.0) ** 2 / total
    p_value = 1.0 - _chi2_cdf_1df(statistic)
    return McNemarResult(
        discordant_ab=discordant_ab,
        discordant_ba=discordant_ba,
        statistic=statistic,
        p_value=p_value,
    )


def _chi2_cdf_1df(x: float) -> float:
    """自由度 1 的卡方 CDF：``erf(sqrt(x/2))``（标量、无第三方依赖）。"""
    if x <= 0.0:
        return 0.0
    return math.erf(math.sqrt(x / 2.0))


def poisson_binomial_prob_at_least(probs: Sequence[float], k: int) -> float:
    """``P(S >= k)``，S = 独立 Bernoulli(probs[i]) 之和（精确 Poisson-binomial，无 RNG）。

    用于「显著优于随机」：随机基线每条记录的期望正确率 ``probs[i]`` 已知，把「随机挑选
    档位」建模为独立非齐次 Bernoulli，其总正确数的分布用动态规划精确求 CDF。
    ``k <= 0`` 返回 1.0；``k > len(probs)`` 返回 0.0。
    """
    n = len(probs)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    # dp[j] = P(S == j)，逐条按 p 更新（概率夹到 [0,1]）。
    dp = [0.0] * (n + 1)
    dp[0] = 1.0
    processed = 0
    for p in probs:
        p = min(1.0, max(0.0, float(p)))
        q = 1.0 - p
        for j in range(processed + 1, 0, -1):
            dp[j] = dp[j] * q + dp[j - 1] * p
        dp[0] *= q
        processed += 1
    return sum(dp[k:])


# ---------------------------------------------------------------- OOD 评测集组装

def load_execution_records(data_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """TwinRouterBench 632 执行型记录（swebench/bfcl/pinchbench），原始 dict 列表。

    复用 :mod:`twinrouterbench.loader`，按 workload 过滤并保序。数据缺失时由 loader
    抛 ``FileNotFoundError``（先 ``python -m twinrouterbench`` 下载）。
    """
    from twinrouterbench.loader import iter_question_bank

    out: list[dict[str, Any]] = []
    for benchmark in EXECUTION_BENCHMARKS:
        out.extend(iter_question_bank(benchmark=benchmark, data_dir=data_dir))
    return out


def execution_records_by_benchmark(
    data_dir: Path | str | None = None,
) -> dict[str, int]:
    """632 执行型各 workload 条数（用于 ``--inspect``）。"""
    counts: dict[str, int] = {b: 0 for b in EXECUTION_BENCHMARKS}
    for row in load_execution_records(data_dir=data_dir):
        b = str(row.get("benchmark", ""))
        if b in counts:
            counts[b] += 1
    return counts


def record_identity(record: Mapping[str, Any], index: int) -> str:
    """TwinRouterBench 记录 id（优先 ``id``，回退 ``prefix_id``，再回退行号）。"""
    for key in ("id", "prefix_id"):
        value = record.get(key)
        if value:
            return str(value)
    return f"row_{index}"


def inspect_ood_set(data_dir: Path | str | None = None) -> dict[str, Any]:
    """组装描述 OOD 评测集（不碰设备数据、不伪造结果），用于 ``--inspect``。

    返回 ``{记录总数, expected, 各 benchmark 条数, 备注}``。632 执行型数依赖
    TwinRouterBench 已下载；额外开源数据集（GSM8K 等）数量需其 JSONL 就位。
    """
    counts = execution_records_by_benchmark(data_dir=data_dir)
    total = sum(counts.values())
    return {
        "total_execution_prefixes": total,
        "expected_execution_prefixes": EXPECTED_EXECUTION_PREFIX,
        "by_benchmark": counts,
        "note": (
            f"632 执行型应 = {EXPECTED_EXECUTION_PREFIX} 条；当前读到 {total} 条"
            + ("（TwinRouterBench 数据已就位）" if total == EXPECTED_EXECUTION_PREFIX else "（数据缺失或未下载）")
        ),
    }


# ---------------------------------------------------------------- 自选开源数据集（GSM8K 起）

# 额外开源数据集 benchmark 键 → 加载器。operator 要加新开源集时，在此注册一个「把本地
# JSONL → 规范记录 dict」的加载函数即可，不碰本模块其余部分。
_EXTRA_LOADERS: dict[str, Any] = {}


def register_extra_loader(benchmark: str, loader: Any) -> None:
    """注册一个开源数据集的加载器（benchmark 键 → 函数(path) -> list[record dict]）。"""
    _EXTRA_LOADERS[benchmark] = loader


def load_extra_dataset(benchmark: str, path: Path | str) -> list[dict[str, Any]]:
    """按注册表载入一个开源数据集；未注册抛 :class:`ValueError`。"""
    loader = _EXTRA_LOADERS.get(benchmark)
    if loader is None:
        raise ValueError(f"未注册的开源数据集：{benchmark!r}；已注册 {sorted(_EXTRA_LOADERS)}")
    return list(loader(path))


# ---------------------------------------------------------------- GSM8K 适配 + 判分

# GSM8K 官方口径：最终数值答案跟在 ``####`` 之后（如 ``#### 16``）；判分 = 预测与参考的
# 最终数值答案等价（去掉千分位逗号/货币符号后按数值比较）。这是确定性、可离线、无需
# LLM judge 的 OOD 判分（math 是 TwinRouterBench 5 类 skill 之外的分布）。
GSM8K_BENCHMARK = "gsm8k"

# 千分位逗号只用「1,234 / 1,123,456」这种每 3 位一组的合法分组匹配（`\d{1,3}(,\d{3})+`），
# 避免 `\d[\d,]*` 把「1,2,3」这类非千分位串去逗号拼成 123 的错误口径。
_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def extract_number(text: str) -> float | None:
    """提取文本里**最后一个**数值（容忍合法千分位逗号 / ``$`` 货币符号），无数字返回 ``None``。

    注：不处理百分号 ``%``——GSM8K 参考答案是裸数值（``#### 16``），不是百分比；如后续数据集
    出现百分比答案，需在调用侧明确「50% → 0.5 还是 50」再扩语义，不要在这里静默猜。
    """
    content = (text or "").replace("$", " ")
    numbers = _NUMBER_RE.findall(content)
    if not numbers:
        return None
    raw = numbers[-1].replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


def judge_gsm8k_answer(predicted: str, reference: str) -> bool | None:
    """GSM8K 确定性判分：预测与参考最终数值答案是否等价。

    - 两者都含数值 → 数值相等为 True，不等为 False（tolerance 1e-9）；
    - 任一不含数值 → ``None``（判不了，不猜）。
    """
    p = extract_number(predicted)
    r = extract_number(reference)
    if p is None or r is None:
        return None
    return abs(p - r) < 1e-9


def load_gsm8k_rows(path: Path | str) -> list[dict[str, Any]]:
    """把 HF ``gsm8k`` 的 JSONL（``{"question": ..., "answer": "... #### <num>"}``）转成
    规范评测记录（``record_id / benchmark / messages / reference_answer``）。

    只转格式，不判 correct（判分由 :func:`judge_gsm8k_answer` 承担，operator 在采数阶段
    对路由/基线输出套用）。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 GSM8K 数据文件：{path}")
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            question = row.get("question")
            answer = row.get("answer") or ""
            if not question:
                raise ValueError(f"{path}:{lineno} 缺 question 字段")
            # record_id 用「实际记录序数」而非物理行号：跳过空行后 id 仍连续稳定。
            records.append(
                {
                    "record_id": f"{GSM8K_BENCHMARK}__{len(records) + 1}",
                    "benchmark": GSM8K_BENCHMARK,
                    "messages": [{"role": "user", "content": str(question)}],
                    "reference_answer": str(answer),
                }
            )
    return records


register_extra_loader(GSM8K_BENCHMARK, load_gsm8k_rows)


# ---------------------------------------------------------------- CLI

def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_metrics(metrics: OodMetrics) -> str:
    lines = [
        "===== OOD 泛化评测指标 =====",
        f"评测记录数       : {metrics.n_records}",
        f"  端侧可执行     : {metrics.n_executable}",
        f"  上云边界场景   : {metrics.n_cloud_boundary}",
        f"  可公平对比数   : {metrics.n_comparable}（有效correct + 强基线 + 三档候选均齐）",
        f"  三档未采齐剔除 : {metrics.n_incomplete_candidates}（有效correct+强基线齐、但 weak/medium/strong 未全采，随机基线不计）",
        "",
        f"路由正确率       : {_fmt_rate(metrics.routed_rate)}",
        f"全用最强正确率   : {_fmt_rate(metrics.strong_rate)}",
        f"随机基线正确率   : {_fmt_rate(metrics.random_rate)}",
        "",
        "--- 路由 vs 全用最强（不退化） ---",
        f"Δ(routed−strong) : {_fmt_rate(metrics.delta_vs_strong)}   "
        f"（不退化 = ≥ 0）",
        f"McNemar 统计量   : {_fmt_rate(metrics.mcnemar_statistic)}   p={_fmt_rate(metrics.mcnemar_p)}",
        f"配对差异（路由对强错 / 强对路由错）: {metrics.routed_wins} / {metrics.strong_wins}",
        "",
        "--- 路由 vs 随机（显著优于） ---",
        f"Δ(routed−random) : {_fmt_rate(metrics.delta_vs_random)}",
        f"P(随机 ≥ 路由)   : {_fmt_rate(metrics.random_p)}   （精确 Poisson-binomial，α={DEFAULT_ALPHA}）",
        "",
        "--- 上云边界场景（M3-⑧ 正确上云） ---",
        f"正确上云决策率   : {_fmt_rate(metrics.cloud_boundary_decision_rate)}   "
        f"（端侧不可执行时路由正确上云的占比）",
    ]
    latency = ""
    if metrics.routed_latency_mean_ms is not None or metrics.strong_latency_mean_ms is not None:
        latency = (
            "\n--- 时延（可选，缺省为 n/a） ---\n"
            f"路由平均时延(ms) : {_fmt_rate(metrics.routed_latency_mean_ms)}\n"
            f"全用最强平均(ms) : {_fmt_rate(metrics.strong_latency_mean_ms)}"
        )
    verdict = (
        "\n===== 结论 =====\n"
        f"不退化      : {'是（Δ≥0）' if metrics.not_degraded else '否（路由正确率低于基线，见 Δ 与 McNemar p）'}\n"
        f"显著优于随机: {'是（p<α 且 Δ>0）' if metrics.better_than_random else '否 / 证据不足'}"
    )
    return "\n".join(lines) + latency + verdict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ood_eval",
        description="M3-⑨ OOD 泛化评测 harness：组装评测集 + M3-⑧ correct 规则 + 指标/显著性。",
    )
    parser.add_argument(
        "--runs", default=None, help="operator 采数 JSONL 路径（一行一条 OodRunRecord）。"
    )
    parser.add_argument(
        "--inspect", action="store_true", help="只列 OOD 评测集组成（TwinRouterBench 632 执行型，不碰设备数据）。"
    )
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（默认走 twinrouterbench.paths）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.inspect:
        info = inspect_ood_set(data_dir=args.data_dir)
        print(f"TwinRouterBench 632 执行型（OOD 评测集）:")
        for benchmark, count in info["by_benchmark"].items():
            print(f"  {benchmark}: {count}")
        print(f"  合计: {info['total_execution_prefixes']} 条")
        print(info["note"])
        print(f"额外开源数据集已注册: {sorted(_EXTRA_LOADERS)}")
        return 0

    if not args.runs:
        raise SystemExit("请提供 --runs <采数 JSONL> 或 --inspect（见 python -m ood_eval --help）。")

    records = load_run_records(args.runs)
    metrics = compute_ood_metrics(records)
    print(_format_metrics(metrics))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())