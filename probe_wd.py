"""w_d 扫描（工单⑦ follow-up）：调 V 公式时延权重，让路由落到质量-时延帕累托前沿。

对 w_d ∈ {0, 0.1, 0.25, 0.5, 1.0, 2.0}（固定 ``w_q=1``）各训一版 score 网络，
跑端到端**离线路由**（打分 → 实例选择；correct 与时延均查 answer_table，**不碰 API**），
输出每个 w_d 的「路由正确率 + 处理时延 + NDCG」扫描表，并对照 medium / strong
单档基线，指出哪个 w_d 让路由「不劣于 medium-only」（质量更高、时延仍省于 strong）。

复用 :mod:`routing_eval.evaluate_routing_seed`（held-out 划分 + 训练 + 路由 vs 强基线）
与 :mod:`routing_eval.evaluate_tier_baseline`（单档基线）。全程离线，worker 可完整跑完。

用法：``python -m probe_wd``（默认多种子扫描：6 个 w_d × 5 seed × 200 epoch = 30 次全量训练，
CPU 上跑完全表需数分钟，非秒级；先用小网格/单种子验证）。
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Mapping, Sequence

import config
import train
from answer_table import AnswerTable
from routing_eval import evaluate_routing_seed, evaluate_tier_baseline

# 扫描网格（工单⑦ follow-up 指定；固定 w_q=1，逐档训 score 网络）。
DEFAULT_WD_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


@dataclass(frozen=True, slots=True)
class WdScanRow:
    """某个 w_d 的扫描结果（多种子均值 ± 标准差）。"""

    w_d: float
    correct_rate_mean: float
    correct_rate_std: float
    latency_mean: float
    latency_std: float
    ndcg_mean: float
    ndcg_std: float
    n_test_prefixes: int


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    """多种子均值 ± **样本**标准差（委托 :func:`train.mean_std`，÷(n−1) 口径）。"""
    return train.mean_std(values)


def scan_wd(
    answer_table: AnswerTable,
    records: Mapping[str, dict],
    *,
    w_d_grid: Sequence[float] = DEFAULT_WD_GRID,
    w_q: float = 1.0,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_frac: float = train.DEFAULT_TRAIN_FRAC,
    epochs: int = train.DEFAULT_EPOCHS,
    lr: float = train.DEFAULT_LR,
) -> list[WdScanRow]:
    """对每个 w_d 各训一版 score 网络并跑端到端离线路由，返回扫描表（多种子均值）。

    每个 w_d 独立地在 held-out 前缀上测「路由选中模型正确率 + 处理时延 + NDCG」，
    全部离线（correct/时延查 answer_table），不碰真实 API。
    """
    if not seeds:
        raise ValueError("seeds 不能为空：至少提供一个随机种子（m21 空种子守卫）。")
    rows: list[WdScanRow] = []
    for w_d in w_d_grid:
        results = [
            evaluate_routing_seed(
                answer_table,
                records,
                seed=seed,
                train_frac=train_frac,
                epochs=epochs,
                lr=lr,
                w_q=w_q,
                w_d=w_d,
            )
            for seed in seeds
        ]
        cr_m, cr_s = _mean_std([r.routed_correct_rate for r in results])
        lat_m, lat_s = _mean_std([r.routed_latency_s for r in results])
        nd_m, nd_s = _mean_std([r.model_ndcg for r in results])
        rows.append(
            WdScanRow(
                w_d=w_d,
                correct_rate_mean=cr_m,
                correct_rate_std=cr_s,
                latency_mean=lat_m,
                latency_std=lat_s,
                ndcg_mean=nd_m,
                ndcg_std=nd_s,
                n_test_prefixes=yield_test_prefix_count(answer_table, seeds[0], train_frac),
            )
        )
    return rows


def yield_test_prefix_count(answer_table: AnswerTable, seed: int, train_frac: float) -> int:
    """一个种子的 held-out 前缀数（供扫描表诊断列，不参与比较）。"""
    prefix_ids = [pid for pid, models in answer_table.items() if len(models) >= 2]
    _, test_ids = train.split_prefixes(prefix_ids, seed, train_frac)
    return len(test_ids)


def tier_baselines(
    answer_table: AnswerTable,
    seeds: Sequence[int],
    train_frac: float,
) -> dict[str, tuple[float, float, int]]:
    """held-out 上 weak/medium/strong 单档基线（正确率均值 / 时延均值 / 前缀数）。

    与 ``scan_wd`` 用同一批种子与划分，保证与路由指标同口径（apples-to-apples）。
    """
    prefix_ids = [pid for pid, models in answer_table.items() if len(models) >= 2]
    per_tier: dict[str, list] = {tier: [] for tier in config.MODEL_TIERS}
    for seed in seeds:
        _, test_ids = train.split_prefixes(prefix_ids, seed, train_frac)
        for tier, profile in config.MODEL_TIERS.items():
            per_tier[tier].append(
                evaluate_tier_baseline(profile.id, test_ids, answer_table)
            )
    out: dict[str, tuple[float, float, int]] = {}
    for tier, bases in per_tier.items():
        cr, _ = _mean_std([b.correct_rate for b in bases])
        lat, _ = _mean_std([b.latency_s for b in bases])
        out[tier] = (cr, lat, bases[0].n_prefixes)
    return out


def full_set_tier_baselines(
    answer_table: AnswerTable,
) -> dict[str, tuple[float, float, int]]:
    """全量前缀（不划分）上 weak/medium/strong 单档基线，用于对照实测口径的 71.3%/7.13s。"""
    all_ids = list(answer_table.keys())
    out: dict[str, tuple[float, float, int]] = {}
    for tier, profile in config.MODEL_TIERS.items():
        b = evaluate_tier_baseline(profile.id, all_ids, answer_table)
        out[tier] = (b.correct_rate, b.latency_s, b.n_prefixes)
    return out


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


# ---------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m probe_wd",
        description="w_d 扫描：各训一版 score 网络跑端到端离线路由，输出质量-时延帕累托表。",
    )
    parser.add_argument(
        "--w-ds",
        default=",".join(str(w) for w in DEFAULT_WD_GRID),
        help=f"逗号分隔的 w_d 扫描网格（默认 {','.join(str(w) for w in DEFAULT_WD_GRID)}）。",
    )
    parser.add_argument("--w-q", type=float, default=1.0, help="质量权重 w_q（扫描时固定）。")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="逗号分隔的随机种子（多种子 + 标准差）。")
    parser.add_argument("--epochs", type=int, default=train.DEFAULT_EPOCHS, help="训练轮数。")
    parser.add_argument("--lr", type=float, default=train.DEFAULT_LR, help="Adam 学习率。")
    parser.add_argument("--train-frac", type=float, default=train.DEFAULT_TRAIN_FRAC, help="held-out 训练占比。")
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    w_ds = [float(x) for x in args.w_ds.split(",") if x.strip() != ""]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    if not w_ds or not seeds:
        print("w_d 网格或种子解析为空：至少给一个 w_d 与一个种子。", file=sys.stderr)
        return 1

    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)

    print(f"answer_table 前缀数 : {len(answer_table)}")
    print(f"w_d 网格            : {w_ds}")
    print(f"种子                : {seeds}  (w_q={args.w_q})\n")

    rows = scan_wd(
        answer_table,
        records,
        w_d_grid=w_ds,
        w_q=args.w_q,
        seeds=seeds,
        train_frac=args.train_frac,
        epochs=args.epochs,
        lr=args.lr,
    )

    print("===== w_d 扫描表（held-out，mean ± std）=====")
    print(f"{'w_d':>6}  {'路由正确率':>16}  {'处理时延(s)':>16}  {'NDCG':>16}   test_prefix")
    for r in rows:
        print(
            f"{r.w_d:>6.2f}  {_fmt(r.correct_rate_mean, r.correct_rate_std):>16}  "
            f"{_fmt(r.latency_mean, r.latency_std):>16}  {_fmt(r.ndcg_mean, r.ndcg_std):>16}   "
            f"{r.n_test_prefixes}"
        )

    held = tier_baselines(answer_table, seeds, args.train_frac)
    full = full_set_tier_baselines(answer_table)

    print("\n===== 单档基线（正确率 / 处理时延 / 前缀数）=====")
    for tier in ("weak", "medium", "strong"):
        hc, hl, hn = held[tier]
        fc, fl, fn = full[tier]
        print(f"  {tier:>6}  held-out: {hc:.4f} / {hl:.3f}s / n={hn}   "
              f"全量: {fc:.4f} / {fl:.3f}s / n={fn}")

    medium_correct = held["medium"][0]
    strong_latency = held["strong"][1]
    medium_correct_full = full["medium"][0]
    strong_latency_full = full["strong"][1]

    # 空数据/NaN 前置守卫：基线或扫描结果不可用时跳过结论诊断，不把 NaN 静默当 0.0（m20）。
    finite_rows = [
        r for r in rows
        if math.isfinite(r.correct_rate_mean) and math.isfinite(r.latency_mean)
    ]
    if not finite_rows or not math.isfinite(medium_correct) or not math.isfinite(strong_latency):
        print("\n无可用 baseline 或扫描结果（answer_table 为空，或缺少 medium/strong 判定），跳过结论诊断。")
        return 0

    print("\n===== 结论（落在 medium↔strong 帕累托前沿段）=====")
    print(f"落点判据：路由正确率均值 − 1σ > medium-only 正确率（held-out {medium_correct:.4f} / "
          f"全量 {medium_correct_full:.4f}）且 处理时延均值 + 1σ < strong-only 时延"
          f"（held-out {strong_latency:.3f}s / 全量 {strong_latency_full:.3f}s）；"
          f"±1σ 容差避免把噪声当达标（m20）。")

    winners = [
        r for r in finite_rows
        if r.correct_rate_mean - r.correct_rate_std > medium_correct
        and r.latency_mean + r.latency_std < strong_latency
    ]
    if winners:
        best = max(winners, key=lambda r: r.correct_rate_mean)
        print(
            f"达标 w_d：{sorted(round(r.w_d, 2) for r in winners)}；"
            f"推荐（正确率最高）w_d={best.w_d:.2f}："
            f"正确率 {best.correct_rate_mean:.4f} / 时延 {best.latency_mean:.3f}s / NDCG {best.ndcg_mean:.4f}"
        )
    else:
        # 无严格达标点时，提示正确率最接近 medium-only 的点（仅作诊断，不伪造达标）。
        best = min(finite_rows, key=lambda r: max(0.0, medium_correct - r.correct_rate_mean))
        print(
            f"扫描网格内无 w_d 同时满足「正确率 > medium-only 且 时延 < strong-only」。"
            f"正确率最接近 medium-only 的是 w_d={best.w_d:.2f}："
            f"正确率 {best.correct_rate_mean:.4f} / 时延 {best.latency_mean:.3f}s。"
        )
        print("说明：调 w_d 无法让路由落到该帕累托前沿段时，需换机制（如 λ 条件化等），不在本工单范围内。")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())