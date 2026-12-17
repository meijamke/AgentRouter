"""M3-⑦ 轨迹 → 训练格式转换 + 重训编排 + 对照（docs/M3-详细设计.md §2⑥、§5⑦）。

把 :mod:`device_trajectory` 采到的真实设备轨迹转成 M1 训练格式，复用 M1 ⑤ 的
:mod:`train`（ranking loss 训练器），**只换数据集、不新写训练器**；再做「重训版 vs
M1 TwinRouterBench 版」在真实设备评测集上的对照，证明重训必要。

三件事：

1. **转换**：:func:`steps_to_answer_table` / :func:`steps_to_records` 把轨迹 step 的
   ``observations``（每步、每模型的 ``StepObservation``）映射回 M1 的
   ``answer_table[prefix][model_id] = AnswerEntry(correct, input_tokens, output_tokens, latency_ms)``
   + ``records[prefix]``（含 ``instance_id`` / ``step_index`` / ``benchmark`` /
   ``messages``，供 :func:`train.build_queries` 与上下文编码使用）；
2. **重训编排**：:func:`retrain_from_steps` 复用 :func:`skill_eval.build_skill_profile` +
   :func:`train.build_queries` + :func:`train.train_score_net`，只喂进真实设备轨迹建的
   答案表，不写训练器；
3. **对照**：:func:`compare_retrained_vs_baseline` 在同一真实设备评测集上对比两个模型
   的 NDCG（vs V）与「路由 vs 全用最强」，输出重训版是否更优。

用法（operator 在设备上跑完采集后）：``python -m trajectory_retrain --trajectories <path>``。
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import routing_eval
import skill_eval
import train
from answer_table import AnswerEntry, AnswerTable
from device_trajectory import (
    DeviceTrajectoryStep,
    default_trajectory_path,
)
from router import ScoreNet

# 训练价值权重（与 train.py 的 W_Q / W_D 一致，可 CLI 覆盖）。
W_Q = train.W_Q
W_D = train.W_D


# ---------------------------------------------------------------- 轨迹 → M1 答案表结构

def steps_to_answer_table(steps: Sequence[DeviceTrajectoryStep]) -> AnswerTable:
    """轨迹 step → M1 答案表结构 ``answer_table[prefix][model_id] = AnswerEntry``。

    每个 step 的 ``observations``（每模型 StepObservation）映射成 AnswerEntry：
    ``correct = success``、``latency_ms = 端到端真实时延``、token 用观测里记录的估算值。
    ``success is None`` 的模型保留 ``correct=None``（未判定，:func:`train.build_queries`
    跳过，不伪造）。
    """
    answer_table: AnswerTable = {}
    for step in steps:
        pid = step.prefix_id
        entries: dict[str, AnswerEntry] = {}
        for model_id, obs in step.observations.items():
            entries[model_id] = AnswerEntry(
                correct=obs.success,
                input_tokens=obs.input_tokens,
                output_tokens=obs.output_tokens,
                latency_ms=obs.end_to_end_latency_ms,
            )
        if entries:
            answer_table.setdefault(pid, {}).update(entries)
    return answer_table


def steps_to_records(steps: Sequence[DeviceTrajectoryStep]) -> dict[str, dict]:
    """轨迹 step → M1 ``records``（``prefix_id → record``，供上下文编码 + 上一步对错索引）。

    record 携带 ``context_encoder.encode`` 与 ``train.build_step_index`` 需要的字段：
    ``id`` / ``instance_id`` / ``step_index`` / ``total_steps`` / ``benchmark`` /
    ``messages``。优先原样保留 step 的原始多轮 messages（与训练分布对齐，m13）；
    仅当轨迹无 messages（旧格式/合成 step）时回退成把 ``context`` 包成单条 user 消息。
    """
    records: dict[str, dict] = {}
    for step in steps:
        pid = step.prefix_id
        records[pid] = {
            "id": pid,
            "prefix_id": pid,
            "instance_id": step.instance_id,
            "step_index": step.step_index,
            "total_steps": step.total_steps,
            "benchmark": step.benchmark,
            "messages": (
                list(step.messages)
                if step.messages
                else [{"role": "user", "content": step.context}]
            ),
        }
    return records


def dataset_from_steps(steps: Sequence[DeviceTrajectoryStep]) -> tuple[AnswerTable, dict[str, dict]]:
    """一步到位：轨迹 step → (answer_table, records)。"""
    return steps_to_answer_table(steps), steps_to_records(steps)


def load_device_trajectories(path: Path | str | None = None) -> list[DeviceTrajectoryStep]:
    """读回设备轨迹 JSONL（逐行 :class:`DeviceTrajectoryStep`）。"""
    from device_trajectory import DeviceTrajectoryStore

    return DeviceTrajectoryStore(path).load()


# ---------------------------------------------------------------- 重训编排（复用 train.py）

def retrain_from_steps(
    train_steps: Sequence[DeviceTrajectoryStep],
    *,
    w_q: float = W_Q,
    w_d: float = W_D,
    lam: float = 1.0,
    epochs: int = train.DEFAULT_EPOCHS,
    lr: float = train.DEFAULT_LR,
    seed: int = train.DEFAULT_SEED,
) -> tuple[ScoreNet, list[train.Query], dict[str, dict[str, float]]]:
    """真实设备轨迹 → 复用 :mod:`train` 重训 score 网络（不新写训练器）。

    返回 ``(model, queries, skill_profile)``：``queries`` 供评测复用，``skill_profile``
    供评测打分复用（画像只用 train 数据算，避免 test 的 correct 泄漏进画像特征）。
    """
    answer_table, records = dataset_from_steps(train_steps)
    benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    skill_profile = skill_eval.build_skill_profile(answer_table, benchmark_of)
    queries = train.build_queries(answer_table, records, skill_profile, w_q, w_d, lam)
    if not queries:
        # 空样本可诊断报错：否则 train_score_net([]) 会走 torch.cat([]) 抛晦涩的 RuntimeError。
        raise ValueError(
            "轨迹未产出可用训练样本：build_queries 为空（success 全为 None，或每个 prefix 的 "
            "correct 非 None 候选不足 2）。请确认轨迹已用 --judge 采集并判定 success 后再重训。"
        )
    model = train.train_score_net(queries, epochs=epochs, lr=lr, seed=seed)
    return model, queries, skill_profile


# ---------------------------------------------------------------- 对照（重训版 vs M1 版）

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _std(xs: Sequence[float]) -> float:
    if not xs:
        return float("nan")
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


@dataclass(frozen=True, slots=True)
class EvalResult:
    """一个模型在真实设备评测集上的路由质量。"""

    n_queries: int
    ndcg_mean: float
    ndcg_std: float
    routed_correct_rate: float
    strong_correct_rate: float


def evaluate_on_steps(
    model: ScoreNet,
    steps: Sequence[DeviceTrajectoryStep],
    skill_profile: Mapping[str, Mapping[str, float]],
    *,
    w_q: float = W_Q,
    w_d: float = W_D,
) -> EvalResult:
    """在真实设备评测集（held-out 轨迹 step）上测一个模型的路由质量。

    NDCG vs V（:func:`train.ndcg`）+ 「路由选中模型 vs 全用最强」（复用
    :func:`routing_eval.evaluate_routed_vs_strong`，correct 查真实设备答案表、不碰设备）。
    """
    answer_table, records = dataset_from_steps(steps)
    queries = train.build_queries(answer_table, records, skill_profile, w_q, w_d)
    orders = [train.predict_order(model, q) for q in queries]
    ndcgs = [train.ndcg(o, q.values) for o, q in zip(orders, queries)]
    cmp = routing_eval.evaluate_routed_vs_strong(model, queries, answer_table, records, skill_profile)
    return EvalResult(
        n_queries=len(queries),
        ndcg_mean=_mean(ndcgs),
        ndcg_std=_std(ndcgs),
        routed_correct_rate=cmp.routed_correct_rate,
        strong_correct_rate=cmp.strong_correct_rate,
    )


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """重训版 vs M1 TwinRouterBench 版在同一真实设备评测集上的对照。"""

    n_eval_queries: int
    retrained_ndcg: float
    baseline_ndcg: float
    retrained_routed_correct: float
    baseline_routed_correct: float

    @property
    def retrained_wins(self) -> bool:
        """重训版是否更优（NDCG 更高，证明重训必要）。"""
        return self.retrained_ndcg > self.baseline_ndcg


def compare_retrained_vs_baseline(
    retrained: ScoreNet,
    baseline: ScoreNet,
    eval_steps: Sequence[DeviceTrajectoryStep],
    skill_profile: Mapping[str, Mapping[str, float]],
    *,
    w_q: float = W_Q,
    w_d: float = W_D,
) -> ComparisonResult:
    """重训版 vs M1 版在真实设备评测集上的路由质量对照。

    两者用同一 ``skill_profile``（由重训 train 集算出）与同一 ``eval_steps``，只换模型。
    """
    r = evaluate_on_steps(retrained, eval_steps, skill_profile, w_q=w_q, w_d=w_d)
    b = evaluate_on_steps(baseline, eval_steps, skill_profile, w_q=w_q, w_d=w_d)
    return ComparisonResult(
        n_eval_queries=r.n_queries,
        retrained_ndcg=r.ndcg_mean,
        baseline_ndcg=b.ndcg_mean,
        retrained_routed_correct=r.routed_correct_rate,
        baseline_routed_correct=b.routed_correct_rate,
    )


# --save 退化门：多种子均值重训 NDCG 必须严格优于基线才保存（容 1e-9 浮点噪声）。
_SAVE_GATE_TOL = 1e-9


def retrained_beats_baseline(
    retrained_ndcg: float,
    baseline_ndcg: float,
    tol: float = _SAVE_GATE_TOL,
) -> bool:
    """--save 退化门：``retrained_ndcg > baseline_ndcg``（含 tol 容差）才放行保存。

    守弱红线 3/4：在线更新会退化需回滚 + 每轮必做新 vs 旧对照。重训版必须严格优于
    M1 TwinRouterBench 基线（多 seed 均值）才允许保存替换；否则拒绝保存并回滚到基线。
    """
    return retrained_ndcg > baseline_ndcg + tol


# ---------------------------------------------------------------- CLI

def _split_prefix_ids(steps: Sequence[DeviceTrajectoryStep], seed: int, train_frac: float) -> tuple[set[str], set[str]]:
    """按 prefix（instance@step）划分 train/test，复用 :func:`train.split_prefixes`。"""
    prefix_ids = [s.prefix_id for s in steps]
    return train.split_prefixes(prefix_ids, seed, train_frac)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m trajectory_retrain",
        description="M3-⑦ 轨迹→训练格式转换 + 复用 M1 train.py 重训 + 对照 M1 TwinRouterBench 版。",
    )
    parser.add_argument("--trajectories", default=None, help=f"设备轨迹 JSONL 路径（默认 {default_trajectory_path()}）。")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="逗号分隔随机种子（多种子 + 标准差）。")
    parser.add_argument("--epochs", type=int, default=train.DEFAULT_EPOCHS, help="重训轮数。")
    parser.add_argument("--lr", type=float, default=train.DEFAULT_LR, help="Adam 学习率。")
    parser.add_argument("--train-frac", type=float, default=train.DEFAULT_TRAIN_FRAC, help="held-out 训练占比。")
    parser.add_argument("--w-q", type=float, default=W_Q, help="质量权重 w_q。")
    parser.add_argument("--w-d", type=float, default=W_D, help="时延权重 w_d。")
    parser.add_argument("--baseline-state", default=None, help="M1 TwinRouterBench 版 score 网络 state_dict（对照基线）。")
    parser.add_argument("--runs-path", default=None, help="M1 runs.jsonl（无 --baseline-state 时训练基线用）。")
    parser.add_argument("--verdicts-path", default=None, help="M1 verdicts.jsonl（无 --baseline-state 时训练基线用）。")
    parser.add_argument("--data-dir", default=None, help="M1 TwinRouterBench 数据目录（无 --baseline-state 时训练基线用）。")
    parser.add_argument("--save", default=None, help="保存重训后的 score 网络 state_dict。")
    return parser


def _load_or_train_baseline(args) -> ScoreNet:
    """M1 TwinRouterBench 版基线：--baseline-state 直接加载；否则从 M1 数据训练。"""
    import torch

    if args.baseline_state:
        model = ScoreNet()
        model.load_state_dict(torch.load(args.baseline_state, map_location="cpu"))
        return model
    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)
    benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    profile = skill_eval.build_skill_profile(answer_table, benchmark_of)
    queries = train.build_queries(answer_table, records, profile, args.w_q, args.w_d)
    return train.train_score_net(queries, epochs=args.epochs, lr=args.lr, seed=0)


def main(argv: Sequence[str] | None = None) -> int:
    import torch

    args = _build_parser().parse_args(argv)
    steps = load_device_trajectories(args.trajectories)
    if not steps:
        print("设备轨迹为空；请先在设备上跑 python -m device_trajectory --judge 采集轨迹。")
        return 0

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    if not seeds:
        print("--seeds 解析为空：至少给一个随机种子。", file=sys.stderr)
        return 1
    baseline = _load_or_train_baseline(args)

    print(f"设备轨迹步数      : {len(steps)}")
    print(f"涉及实例数        : {len({s.instance_id for s in steps})}")

    results: list[ComparisonResult] = []
    for seed in seeds:
        train_ids, test_ids = _split_prefix_ids(steps, seed, args.train_frac)
        train_steps = [s for s in steps if s.prefix_id in train_ids]
        test_steps = [s for s in steps if s.prefix_id in test_ids]

        retrained, _, skill_profile = retrain_from_steps(
            train_steps, w_q=args.w_q, w_d=args.w_d, epochs=args.epochs, lr=args.lr, seed=seed
        )
        cmp = compare_retrained_vs_baseline(
            retrained, baseline, test_steps, skill_profile, w_q=args.w_q, w_d=args.w_d
        )
        results.append(cmp)
        print(
            f"seed {seed}: eval={cmp.n_eval_queries} "
            f"NDCG(重训/M1)={cmp.retrained_ndcg:.4f}/{cmp.baseline_ndcg:.4f} "
            f"路由正确率(重训/M1)={cmp.retrained_routed_correct:.4f}/{cmp.baseline_routed_correct:.4f}"
        )

    r_ndcg = _mean([c.retrained_ndcg for c in results])
    b_ndcg = _mean([c.baseline_ndcg for c in results])
    r_correct = _mean([c.retrained_routed_correct for c in results])
    b_correct = _mean([c.baseline_routed_correct for c in results])

    print("\n===== 重训 vs M1 TwinRouterBench 版（真实设备评测集，多 seed 均值）=====")
    print(f"NDCG vs V        : 重训={r_ndcg:.4f}   M1={b_ndcg:.4f}   "
          f"差异={r_ndcg - b_ndcg:+.4f}（>0 证明重训必要）")
    print(f"路由正确率        : 重训={r_correct:.4f}   M1={b_correct:.4f}")

    if args.save:
        # 退化门：多种子均值重训 NDCG 必须严格优于 M1 基线才保存；否则拒绝保存并给回滚建议
        # （守弱红线 3/4：在线更新会退化需回滚 + 每轮必做新 vs 旧对照）。
        if not retrained_beats_baseline(r_ndcg, b_ndcg):
            print(
                f"重训模型未保存：多种子均值 NDCG 重训={r_ndcg:.4f} 未严格优于 M1={b_ndcg:.4f}"
                f"（退化门拦下）。"
            )
            print(
                "回滚建议：保持当前 M1 TwinRouterBench 基线不变，不替换线上 score 权重；"
                "请检查轨迹采集/判定质量与训练超参后重试。"
            )
            return 1
        # 用第一个种子重训出的模型保存（与 train.py --save 同款口径）。
        train_ids, _ = _split_prefix_ids(steps, seeds[0], args.train_frac)
        train_steps = [s for s in steps if s.prefix_id in train_ids]
        retrained, _, _ = retrain_from_steps(
            train_steps, w_q=args.w_q, w_d=args.w_d, epochs=args.epochs, lr=args.lr, seed=seeds[0]
        )
        torch.save(retrained.state_dict(), args.save)
        print(f"重训模型已保存    : {args.save}")

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())