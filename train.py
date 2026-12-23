"""排序网络训练 + 验收（docs/M1-详细设计.md §4/§7/§9，工单⑤）。

把离线答案表（runs.jsonl + verdicts.jsonl + question_bank）变成监督排序数据：

1. 每 (prefix, model) 算真实价值 ``V = w_q·correct − w_d·处理时延估算``；
   ``处理时延估算 = input_tokens/input_tps + output_tokens/output_tps``（§7）；
2. 按 prefix（query）组内对时延做 min-max 归一化（使质量 0/1 与时延可比，
   对应 §226 的 w_q/w_d「手工先验」口径）；
3. 只训 ``correct 非 None`` 的样本（执行型未判定跳过）；
4. listwise ranking loss（ListNet：softmax(V) 与 softmax(score) 的交叉熵）训 score 网络；
5. 验收（§9）：
   - NDCG vs V 排序（held-out，多种子均值±标准差）；
   - 分化任务上 strong 排第一比例（vs 随机 1/3 与单维度基线）；
   - 消融：比「仅按质量」「仅按速度」单维度基线 NDCG 显著更高；
   - score 前向 ≤ 1ms（CPU 近似测）。

数据规模很小（mtrag/qmsum 共 338 prefix × 3 模型），全量离线训练秒级完成，
**不碰真实 API**（答案表已由 ④a④b 真实跑出）。用法：``python -m train``。
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

import config
import context_encoder
import router
import skill_eval
from answer_table import AnswerEntry, AnswerTable
from context_encoder import ContextFeatures
from evaluator import (
    answer_table_with_correct,
    default_verdicts_path,
    iter_verdict_records,
)
from router import INPUT_DIM, ScoreNet, count_parameters
from scoring_pipeline import default_runs_path, load_run_map

# 小矩阵（几百行 × 16 维）的 CPU 前向/反向用单线程更快：多线程同步开销远大于并行收益。
torch.set_num_threads(1)

# ---- 价值权重（§7 的 w_q / w_d，手工先验；默认 1.0/1.0，CLI --w-q/--w-d 可覆盖；
#      §226 已注明残留，M2 用 λ 条件化缓解；w_d 的帕累托扫描见 probe_wd.py）
#      口径（架构符合性审视）：附录注明「实测 w_d=1.0 被全用 medium 支配、调 w_d=0.25 才落
#      medium↔strong 前沿」；代码默认仍 W_D=1.0（残留，未逐字对齐 0.25），以 probe_wd.py
#      扫描定 M1 先验值、或 CLI --w-d 覆盖；部署期动态权衡交 M2 λ 旋钮。
W_Q = 1.0  # 质量权重（correct ∈ {0,1}）
W_D = 1.0  # 时延惩罚权重（组内 min-max 归一化后 ∈ [0,1]）

# 训练超参默认值（code-review S3）：各 CLI（train / trajectory_store / trajectory_retrain /
# device_trajectory / probe_wd）共用同一口径，避免 200 / 0.05 / 0 散落硬编码。
DEFAULT_EPOCHS = 200
DEFAULT_LR = 0.05
DEFAULT_SEED = 0
DEFAULT_TRAIN_FRAC = 0.8

STRONG_ID = config.MODEL_TIERS["strong"].id

# NDCG 增益：gain = 2^V（V ∈ [-w_d, w_q]，指数映射到正值且保序，标准分级相关性做法）。
_GAIN_BASE = 2.0


# ---------------------------------------------------------------- 答案表 & 记录

def load_answer_table(
    runs_path: Path | str | None = None,
    verdicts_path: Path | str | None = None,
) -> AnswerTable:
    """从 runs.jsonl + verdicts.jsonl 重建 ``answer_table``（tokens + correct）。"""
    runs_path = Path(runs_path) if runs_path else default_runs_path()
    verdicts_path = Path(verdicts_path) if verdicts_path else default_verdicts_path()
    runs = load_run_map(runs_path).values()
    verdicts = iter_verdict_records(verdicts_path)
    return answer_table_with_correct(runs, verdicts)


def load_records(data_dir: Path | str | None = None) -> dict[str, dict]:
    """question_bank → ``{prefix_id: record}``（prefix_id 用记录自带 ``id``）。"""
    from twinrouterbench.loader import load_question_bank

    rows = load_question_bank(data_dir=data_dir)
    records: dict[str, dict] = {}
    for i, r in enumerate(rows):
        pid = r.get("id") or r.get("prefix_id") or f"row_{i}"
        records[str(pid)] = r
    return records


# ---------------------------------------------------------------- 上一步对错

def build_step_index(records: Mapping[str, dict]) -> dict[tuple[str, int], str]:
    """``{(instance_id, step_index): prefix_id}``，用于查同实例的上一步。"""
    index: dict[tuple[str, int], str] = {}
    for pid, rec in records.items():
        iid = rec.get("instance_id")
        step = rec.get("step_index")
        if iid is not None and step is not None:
            index[(str(iid), int(step))] = pid
    return index


def previous_step_entries(
    record: Mapping[str, object],
    step_index: Mapping[tuple[str, int], str],
    answer_table: AnswerTable,
) -> dict[str, AnswerEntry]:
    """返回同实例上一步的 ``{model_id: AnswerEntry}``（第一步/单步返回空）。"""
    iid = record.get("instance_id")
    step = record.get("step_index")
    if iid is None or step is None:
        return {}
    prev_pid = step_index.get((str(iid), int(step) - 1))
    if prev_pid is None:
        return {}
    return answer_table.get(prev_pid, {})


# ---------------------------------------------------------------- 价值 V

def compute_delay(entry: AnswerEntry, profile) -> float:
    """处理时延估算 = input_tokens/input_tps + output_tokens/output_tps（§7）。"""
    return entry.input_tokens / profile.input_tps + entry.output_tokens / profile.output_tps


def compute_group_values(
    corrects: Mapping[str, bool | float],
    delays: Mapping[str, float],
    w_q: float = W_Q,
    w_d: float = W_D,
    lam: float = 1.0,
) -> dict[str, float]:
    """一个 prefix（query）内的 V：质量 − λ·组内 min-max 归一化时延。

    映射说明（架构符合性审视）：§6.2 字面公式是 ``V = w_q·correct − w_d·处理时延``
    （原始秒值）；实现引入两处口径——① 组内 min-max 归一化时延（使质量 0/1 与时延可比），
    ② λ 乘时延项（§2.4 旋钮，默认 1）——属提示级取舍，不改公式语义。

    ``corrects`` 可为 ``bool``（M1 的 0/1 GT）或 ``float``（M2 的替代信号软标签，见
    :mod:`online_update`）；``lam`` 是 λ 延迟惩罚系数（§2.4，默认 1），放大/缩小
    时延项惩罚而不重训。
    """
    if not corrects:
        return {}  # 空组无候选：防御空序列 min() 崩（调用方通常已按 correct 非 None 过滤）
    missing = set(corrects) - set(delays)
    if missing:
        raise ValueError(f"delays 缺键（corrects/delays 必须同键）：{sorted(missing)}")
    lo = min(delays.values())
    hi = max(delays.values())

    def _norm(d: float) -> float:
        return (d - lo) / (hi - lo) if hi > lo else 0.0

    return {
        m: w_q * float(corrects[m]) - lam * w_d * _norm(delays[m])
        for m in corrects
    }


# ---------------------------------------------------------------- 数据集

@dataclass(frozen=True, slots=True)
class Query:
    """一个 prefix（query）上的候选排序样本。"""

    prefix_id: str
    benchmark: str
    model_ids: list[str]  # correct 非 None 的候选（顺序稳定）
    features: dict[str, list[float]]  # model_id → 17 维特征向量（context8+profile8+λ1）
    delays: dict[str, float]  # model_id → 处理时延估算（供 speed-only 基线/诊断）
    values: dict[str, float]  # model_id → V（训练 GT / 评测理想排序）


def build_queries(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    skill_profile: Mapping[str, Mapping[str, float]],
    w_q: float = W_Q,
    w_d: float = W_D,
    lam: float = 1.0,
) -> list[Query]:
    """把答案表 → 排序样本列表（只保留 correct 非 None 且候选 ≥ 2 的 prefix）。"""
    step_index = build_step_index(records)
    queries: list[Query] = []
    for prefix_id, models in answer_table.items():
        record = records.get(prefix_id)
        if record is None:
            continue
        valid = {m: e for m, e in models.items() if e.correct is not None}
        if len(valid) < 2:
            continue

        prev = previous_step_entries(record, step_index, answer_table)
        delays = {m: compute_delay(e, config.MODEL_PROFILES[m]) for m, e in valid.items()}
        values = compute_group_values(
            {m: bool(e.correct) for m, e in valid.items()}, delays, w_q, w_d, lam
        )

        features: dict[str, list[float]] = {}
        for m, e in valid.items():
            prev_entry = prev.get(m)
            prev_correct = prev_entry.correct if prev_entry is not None else None
            ctx: ContextFeatures = context_encoder.encode(record, prev_correct=prev_correct)
            profile = router.profile_features(
                config.MODEL_PROFILES[m], skill_profile.get(m, {})
            )
            features[m] = ctx.to_vector() + profile + [lam]

        queries.append(
            Query(
                prefix_id=prefix_id,
                benchmark=str(record.get("benchmark", "")),
                model_ids=sorted(valid),
                features=features,
                delays=delays,
                values=values,
            )
        )
    return queries


# ---------------------------------------------------------------- ranking loss

def listnet_loss(scores: torch.Tensor, values: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """ListNet listwise loss：softmax(V) 与 softmax(score) 的交叉熵（KL）。

    ``scores``/``values`` 形状 ``(batch, n_candidates)``。
    """
    target = F.softmax(values / temperature, dim=-1)
    logp = F.log_softmax(scores / temperature, dim=-1)
    return -(target * logp).sum(dim=-1).mean()


def _query_tensors(query: Query) -> tuple[torch.Tensor, torch.Tensor]:
    ids = query.model_ids
    x = torch.tensor([query.features[m] for m in ids], dtype=torch.float32)
    v = torch.tensor([query.values[m] for m in ids], dtype=torch.float32)
    return x, v


def train_score_net(
    queries: Sequence[Query],
    *,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
    init_state: Mapping[str, torch.Tensor] | None = None,
) -> ScoreNet:
    """用 ListNet 监督排序训 score 网络（CPU 即可，秒级）。

    所有 query 拼成一个大 batch 做单次前向/反向（避免逐 query 反向的开销）；
    loss 按 query 分组计算后取均值（候选数可不同）。

    ``init_state`` 为旧权重 ``state_dict`` 时从其精调（M2 在线更新：新 vs 旧对照后
    才下发），缺省随机初始化。
    """
    torch.manual_seed(seed)
    model = ScoreNet()
    if init_state is not None:
        model.load_state_dict(init_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    xs: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for q in queries:
        x, v = _query_tensors(q)
        xs.append(x)
        vs.append(v)

    sizes = {x.shape[0] for x in xs}
    if len(sizes) == 1:
        # 候选数统一（真实数据全为 3）：堆成 [N, C, INPUT_DIM] 单次前向/反向，无逐 query 循环。
        x_batch = torch.stack(xs, dim=0)
        v_batch = torch.stack(vs, dim=0)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = listnet_loss(model(x_batch), v_batch)
            loss.backward()
            optimizer.step()
    else:
        # 候选数不统一：拼接后按边界分组算 loss。
        x_all = torch.cat(xs, dim=0)
        bounds = [0]
        for x in xs:
            bounds.append(bounds[-1] + x.shape[0])
        for _ in range(epochs):
            optimizer.zero_grad()
            scores = model(x_all)
            losses = [
                listnet_loss(scores[bounds[i]:bounds[i + 1]], vs[i]) for i in range(len(xs))
            ]
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
    return model


# ---------------------------------------------------------------- λ 条件化训练（M3.5-④）

# λ 条件化训练采样的 λ 集合：同一批 3 单模型数据按多个 λ 建样本，使 score 网络第 17 维 λ
# 学到「低 λ 质量优先 / 高 λ 延迟优先」的排序响应（换偏好免重训，§2.4）。不新增数据、
# 不改网络结构、不训复合画像（复合画像由能力内插进入路由，见 routing_eval）。
LAMBDA_CONDITIONED_VALUES: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


def build_lambda_conditioned_queries(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    skill_profile: Mapping[str, Mapping[str, float]],
    w_q: float = W_Q,
    w_d: float = W_D,
    lambdas: Sequence[float] = LAMBDA_CONDITIONED_VALUES,
) -> list[Query]:
    """把同一批数据按多个 λ 值各建一遍排序样本（λ 作为 score 网络第 17 维输入）。

    每个 prefix 在多个 λ 下重复出现，但 V 的时延惩罚随 λ 变化（:func:`compute_group_values`），
    特征向量的第 17 维也写对应 λ——让网络学到 λ 对排序的作用。
    """
    queries: list[Query] = []
    for lam in lambdas:
        queries.extend(
            build_queries(answer_table, records, skill_profile, w_q=w_q, w_d=w_d, lam=lam)
        )
    return queries


def train_lambda_conditioned_score_net(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    skill_profile: Mapping[str, Mapping[str, float]],
    *,
    lambdas: Sequence[float] = LAMBDA_CONDITIONED_VALUES,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
) -> ScoreNet:
    """训一个 λ 条件化的 score 网络（复用 :func:`build_queries` / :func:`train_score_net`）。

    与 :func:`train_score_net` 的唯一区别：用 :func:`build_lambda_conditioned_queries`
    在多个 λ 下建样本，使第 17 维 λ 真正参与学习。
    """
    queries = build_lambda_conditioned_queries(
        answer_table, records, skill_profile, lambdas=lambdas
    )
    return train_score_net(queries, epochs=epochs, lr=lr, seed=seed)


# ---------------------------------------------------------------- 评测

def predict_order(model: ScoreNet, query: Query) -> list[str]:
    """score 降序 → 画像 id 排序。"""
    x, _ = _query_tensors(query)
    with torch.no_grad():
        scores = model(x)
    order = sorted(range(len(query.model_ids)), key=lambda i: -scores[i].item())
    return [query.model_ids[i] for i in order]


def quality_only_order(query: Query, skill_profile: Mapping[str, Mapping[str, float]]) -> list[str]:
    """单维度基线：仅按质量（该 benchmark 的 per-skill 正确率降序）。"""
    skill = skill_eval.benchmark_to_skill(query.benchmark)

    def rate(m: str) -> float:
        return skill_profile.get(m, {}).get(skill, 0.0) if skill else 0.0

    return sorted(query.model_ids, key=lambda m: -rate(m))


def speed_only_order(query: Query) -> list[str]:
    """单维度基线：仅按速度（处理时延估算升序）。"""
    return sorted(query.model_ids, key=lambda m: query.delays[m])


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """均值 + **样本**标准差（÷(n−1)，非总体 ÷n）。

    空序列返回 ``(NaN, NaN)``；单样本无离散度，std 记 0。供多 seed 指标汇报
    （routing_eval / probe_wd 等）统一口径，避免用总体方差系统性低估离散度。
    """
    if not values:
        return float("nan"), float("nan")
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def ndcg(order: Sequence[str], values: Mapping[str, float], k: int | None = None) -> float:
    """NDCG@k vs V 排序（gain = 2^V，正值保序）。

    ``idcg == 0``（即 ``values`` 为空、无理想排序）时 NDCG 语义无定义，返回 ``NaN``，
    调用方（多前缀均值/汇总）应显式跳过，而不是当「完美分 1.0」。
    """
    ids = list(order)
    if k is not None:
        ids = ids[:k]
    if not ids or not values:
        return float("nan")

    def _dcg(seq: Sequence[str]) -> float:
        return sum(_GAIN_BASE ** values[m] / math.log2(i + 2) for i, m in enumerate(seq))

    ideal = sorted(values, key=lambda m: -values[m])
    dcg = _dcg(ids)
    idcg = _dcg(ideal if k is None else ideal[:k])
    return dcg / idcg if idcg > 0 else float("nan")


def strong_first_rate(orders: Sequence[Sequence[str]]) -> float:
    """strong 排第一的比例（orders 为若干前缀的画像 id 排序）。"""
    if not orders:
        return float("nan")
    return sum(1 for o in orders if o and o[0] == STRONG_ID) / len(orders)


def measure_forward_ms(model: ScoreNet, n: int = 1000) -> float:
    """CPU 上单次前向的近似耗时（毫秒），先 warmup 一次。"""
    model.eval()
    x = torch.randn(1, INPUT_DIM)
    with torch.no_grad():
        model(x)  # warmup
        start = time.perf_counter()
        for _ in range(n):
            model(x)
        elapsed = (time.perf_counter() - start) * 1000.0 / n
    return elapsed


def split_prefixes(prefix_ids: Sequence[str], seed: int, train_frac: float = DEFAULT_TRAIN_FRAC) -> tuple[set[str], set[str]]:
    """按 prefix（query）分组划分 train/test（held-out，不按模型行泄漏）。"""
    rng = random.Random(seed)
    ids = sorted(set(prefix_ids))
    rng.shuffle(ids)
    k = int(len(ids) * train_frac)
    return set(ids[:k]), set(ids[k:])


@dataclass(frozen=True, slots=True)
class SeedResult:
    """单次种子的评测结果。"""

    seed: int
    train_queries: int
    test_queries: int
    model_ndcg: float
    quality_ndcg: float
    speed_ndcg: float
    model_strong_first: float
    quality_strong_first: float
    speed_strong_first: float


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(var)


def evaluate_seed(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    *,
    seed: int,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    w_q: float = W_Q,
    w_d: float = W_D,
) -> SeedResult:
    """单次种子：划分 → 训 train（画像只用 train）→ 测 test（网络 + 两基线）。"""
    prefix_ids = [pid for pid, models in answer_table.items() if len(models) >= 2]
    train_ids, test_ids = split_prefixes(prefix_ids, seed, train_frac)

    train_table = {p: answer_table[p] for p in train_ids}
    benchmark_of = {p: records[p].get("benchmark", "") for p in records if p in answer_table}

    # 画像只用 train 前缀计算，避免 test 的 correct 泄漏进画像特征。
    skill_profile = skill_eval.build_skill_profile(train_table, benchmark_of)

    train_queries = [
        q for q in build_queries(train_table, records, skill_profile, w_q, w_d)
        if q.prefix_id in train_ids
    ]
    model = train_score_net(train_queries, epochs=epochs, lr=lr, seed=seed)

    # test 画像也用 train 前缀（held-out 口径一致）。
    test_table = {p: answer_table[p] for p in test_ids}
    test_queries = [
        q for q in build_queries(test_table, records, skill_profile, w_q, w_d)
        if q.prefix_id in test_ids
    ]

    model_orders = [predict_order(model, q) for q in test_queries]
    quality_orders = [quality_only_order(q, skill_profile) for q in test_queries]
    speed_orders = [speed_only_order(q) for q in test_queries]

    model_ndcg = _mean_std([ndcg(o, q.values) for o, q in zip(model_orders, test_queries)])[0]
    quality_ndcg = _mean_std([ndcg(o, q.values) for o, q in zip(quality_orders, test_queries)])[0]
    speed_ndcg = _mean_std([ndcg(o, q.values) for o, q in zip(speed_orders, test_queries)])[0]

    return SeedResult(
        seed=seed,
        train_queries=len(train_queries),
        test_queries=len(test_queries),
        model_ndcg=model_ndcg,
        quality_ndcg=quality_ndcg,
        speed_ndcg=speed_ndcg,
        model_strong_first=strong_first_rate(model_orders),
        quality_strong_first=strong_first_rate(quality_orders),
        speed_strong_first=strong_first_rate(speed_orders),
    )


# ---------------------------------------------------------------- CLI

def _fmt_metric(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m train",
        description="排序网络训练 + 验收（ListNet 监督排序，全离线，不碰真实 API）。",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4", help="逗号分隔的随机种子（多种子 + 标准差）。")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="训练轮数。")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Adam 学习率。")
    parser.add_argument("--train-frac", type=float, default=DEFAULT_TRAIN_FRAC, help="held-out 训练占比。")
    parser.add_argument("--w-q", type=float, default=W_Q, help="质量权重 w_q。")
    parser.add_argument("--w-d", type=float, default=W_D, help="时延权重 w_d。")
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录。")
    parser.add_argument("--save", default=None, help="保存训练好的模型 state_dict（最后一个种子）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    answer_table = load_answer_table(args.runs_path, args.verdicts_path)
    records = load_records(data_dir=args.data_dir)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    print(f"answer_table 前缀数 : {len(answer_table)}")
    judged = sum(
        1 for models in answer_table.values() if any(e.correct is not None for e in models.values())
    )
    print(f"含 correct 非 None 前缀数 : {judged}")

    results: list[SeedResult] = []
    for seed in seeds:
        r = evaluate_seed(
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
            f"strong-first(model/quality/speed)={r.model_strong_first:.4f}/{r.quality_strong_first:.4f}/{r.speed_strong_first:.4f}"
        )

    model_ndcg_m, model_ndcg_s = _mean_std([r.model_ndcg for r in results])
    quality_ndcg_m, quality_ndcg_s = _mean_std([r.quality_ndcg for r in results])
    speed_ndcg_m, speed_ndcg_s = _mean_std([r.speed_ndcg for r in results])
    sf_m, sf_s = _mean_std([r.model_strong_first for r in results])
    qf_m, qf_s = _mean_std([r.quality_strong_first for r in results])
    sp_m, sp_s = _mean_std([r.speed_strong_first for r in results])

    print("\n===== 汇总（mean ± std，多 seed）=====")
    print(f"NDCG vs V        : model={_fmt_metric(model_ndcg_m, model_ndcg_s)}  "
          f"quality-only={_fmt_metric(quality_ndcg_m, quality_ndcg_s)}  "
          f"speed-only={_fmt_metric(speed_ndcg_m, speed_ndcg_s)}")
    print(f"strong 排第一比例 : model={_fmt_metric(sf_m, sf_s)}  "
          f"quality-only={_fmt_metric(qf_m, qf_s)}  "
          f"speed-only={_fmt_metric(sp_m, sp_s)}  "
          f"(随机≈1/3)")

    # 参数规模 + 推理延迟（用一个种子训出的模型测；画像用全量数据即可，此两指标与画像无关）。
    full_benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    full_profile = skill_eval.build_skill_profile(answer_table, full_benchmark_of)
    sample_queries = build_queries(answer_table, records, full_profile)
    probe_model = train_score_net(sample_queries, epochs=args.epochs, lr=args.lr, seed=seeds[0])
    print(f"\nscore 网络参数    : {count_parameters(probe_model)}（≈1.9 万）")
    print(f"score 前向(CPU)   : {measure_forward_ms(probe_model):.3f} ms（≤ 1ms 达标线）")

    if args.save:
        torch.save(probe_model.state_dict(), args.save)
        print(f"模型已保存        : {args.save}")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
