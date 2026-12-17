"""M2 在线更新 online_update.py（docs/M2-详细设计.md §3/§4，工单 M2-⑤）。

M2 闭环的最后一块：把 M2-② WPM（:mod:`wpm`）+ M2-③ Self-Credit（:mod:`self_credit`）
构造的「替代信号」用于在线精调 score 网络，并做「新/旧对照 → 不退化才版本化下发」。

数据流（§3）：

    trajectory_store 轨迹 + wpm 进度信号 + self_credit credit（替代信号）
      → 用替代信号构造训练样本（替代 M1 的 correct GT，软标签）
      → 复用 :mod:`train`（ListNet）从旧权重精调 score 网络
      → 新权重 vs 旧权重在 held-out 上对照（NDCG vs 软 V）
      → 不退化才版本化下发（VersionedStore），防退化是硬门

替代信号的软标签口径（§2.1/§2.2）：

- WPM 三态 → 质量 `q`：progressed=1.0、stalled=0.5、regressed=0.0；判不了→无信号（跳过该样本）；
- Self-Credit → 重要性 `w`（组内归一化的连续 `credits[0]` ∈ [0,1]；判不了→1.0 单步全额归因）；
- ``soft_correct = 0.5 + w·(q − 0.5)`` ∈ [0,1]，只落到**被执行的模型**上，未执行候选记 0.5
  （未知中性）——替代 M1 的逐候选 correct GT（开放域没有每步 GT）。

λ 旋钮（§2.4，见 :mod:`router`）：score 网络输入加 λ（第 17 维），``V = w_q·soft_correct
− λ·w_d·组内归一化时延``；换偏好（faster→λ×2、accurate→λ÷2）免重训，限 [0.25,4]。

约束：

- 复用 M2-②/③ 替代信号 + M1 :mod:`train`（``train_score_net``/``compute_group_values``），
  不新写训练器；
- 严禁 mock：本模块**只读**真实采集的 trajectories/progress/credit JSONL（真实 API 产物），
  不自行调 API，也不伪造信号；对照/下发都真跑；
- 防退化硬门：``new_ndcg >= old_ndcg`` 才版本化下发，否则不下发并给出拦截原因。

用法：``python -m online_update``（读真实 trajectories/progress/credit，精调 → 对照 → 下发）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

import config
import routing_eval
import train
from router import LAMBDA_DEFAULT, ScoreNet
from train import Query

# 环境变量：覆盖 score 权重版本目录（仓库外，不进 git）。
VERSIONS_ENV = "AGENTROUTER_SCORE_VERSIONS_DIR"

# 未执行候选的「未知」软正确率（无替代信号，中性）。
NEUTRAL_CORRECT = 0.5

# WPM 三态 → 质量分。判不了（signal=None）→ 无信号，样本跳过。
_PROGRESS_QUALITY = {"progressed": 1.0, "stalled": 0.5, "regressed": 0.0}


# ---------------------------------------------------------------- 替代信号 → 软标签

def progress_quality(signal: Any) -> float | None:
    """WPM 三态（:class:`wpm.ProgressSignal` 枚举或小写字符串）→ 质量分 [0,1]。

    无法识别 / ``None``（判不了）返回 ``None``（不猜）。
    """
    if signal is None:
        return None
    value = getattr(signal, "value", signal)
    if not isinstance(value, str):
        return None
    return _PROGRESS_QUALITY.get(value.strip().lower())


def soft_correct(progress_signal: Any, credit_importance: float | None = 1.0) -> float | None:
    """替代信号 → 软正确率 ``0.5 + w·(q − 0.5)`` ∈ [0,1]，替代 M1 的 correct GT。

    ``w`` = Self-Credit 重要性（组内归一化的连续 credit ∈ [0,1]，关键步≈1、非关键≈0 是
    其二元退化），缺省 1.0（判不了时单步全额归因，只信 WPM）；``q`` = WPM 质量分。
    WPM 判不了 → ``None``（该样本无替代信号，跳过）。
    """
    q = progress_quality(progress_signal)
    if q is None:
        return None
    w = 1.0 if credit_importance is None else float(credit_importance)
    w = min(1.0, max(0.0, w))
    return 0.5 + w * (q - 0.5)


def credit_importance_from_record(record: Mapping[str, Any]) -> float:
    """从 credit.jsonl 的一行提取「这一步的重要性」∈ [0,1]（单步轨迹取首步）。

    - ``credits[0]`` 优先（Self-Credit 组内归一化的连续重要性分数，保留逐步粗细粒度）；
    - 回退 ``key_steps[0]``（Self-Credit 关键与否的二元信号，仅当 ``credits`` 缺失时覆盖）；
    - 都缺失 / 判不了（``credits=null``）→ 1.0（单步全额归因，退化为只信 WPM）。
    """
    credits = record.get("credits")
    if isinstance(credits, (list, tuple)) and credits:
        v = credits[0]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return min(1.0, max(0.0, float(v)))
    key_steps = record.get("key_steps")
    if isinstance(key_steps, (list, tuple)) and key_steps:
        return 1.0 if key_steps[0] else 0.0
    return 1.0


# ---------------------------------------------------------------- 真实信号文件读入（只读）

def load_progress_signals(progress_path: Path | str) -> dict[str, Any]:
    """读 wpm 的 progress.jsonl → ``{query_id: ProgressSignal|None}``（同 id 后写覆盖）。"""
    from wpm import iter_progress_records, parse_signal

    signals: dict[str, Any] = {}
    for record in iter_progress_records(progress_path):
        query_id = str(record.get("query_id") or "")
        if query_id:
            signals[query_id] = parse_signal(record.get("signal"))
    return signals


def load_credit_importance(credit_path: Path | str) -> dict[str, float]:
    """读 self_credit 的 credit.jsonl → ``{query_id: 重要性}``（同 id 后写覆盖）。"""
    from self_credit import iter_credit_records

    weights: dict[str, float] = {}
    for record in iter_credit_records(credit_path):
        query_id = str(record.get("query_id") or "")
        if query_id:
            weights[query_id] = credit_importance_from_record(record)
    return weights


# ---------------------------------------------------------------- 训练样本构造

def estimate_tokens(text: str | None) -> int:
    """粗略字符→token 估算（÷4，供所有候选的时延估算；与 M1 的 usage token 口径对齐）。"""
    if not text:
        return 1
    return max(1, (len(text) + 3) // 4)


def delay_for_candidate(trajectory: Any, model_id: str, profile) -> float:
    """候选模型这一条的时延（秒）。

    所有候选（含被执行模型）都用同一口径估算：``est_tokens(context)/input_tps +
    est_tokens(output)/output_tps``——与 M1 的 :func:`train.compute_delay` 一致（tokens/tps，
    不进实测 ``latency_ms``）。开放域轨迹只有 ``output``/``latency_ms``、没有 usage，
    故 token 数走字符÷4 估算；``output`` 是被执行模型的输出，作为所有候选的输出长度代理
    （骨架估算，不是 mock：画像 tps 为真实实测值，字符/输出为真实采集）。
    """
    in_tokens = estimate_tokens(getattr(trajectory, "context", None))
    out_tokens = estimate_tokens(getattr(trajectory, "output", None))
    return in_tokens / profile.input_tps + out_tokens / profile.output_tps


def build_update_query(
    trajectory: Any,
    record: Mapping[str, object],
    progress_signal: Any,
    credit_importance: float | None,
    *,
    lam: float = LAMBDA_DEFAULT,
    w_q: float = train.W_Q,
    w_d: float = train.W_D,
    skill_profile: Mapping[str, Mapping[str, float]] | None = None,
) -> Query | None:
    """一条轨迹 → 一个 listwise 排序样本（:class:`train.Query`，候选 = 轨迹 ranked 模型）。

    - 被执行的模型：``soft_correct`` = 替代信号软标签；未执行候选：0.5（未知中性）；
    - 时延：所有候选统一用 tokens/tps 估算（与 M1 ``compute_delay`` 同口径，不混入实测 latency）；
    - ``V = w_q·soft_correct − λ·w_d·组内 min-max 归一化时延``（复用 ``train.compute_group_values``）；
    - 特征 17 维 = context(8) + profile(8) + λ(1)（复用 ``routing_eval.route_features``）。

    无替代信号（WPM 判不了）/ 无被执行模型 / 候选不足 2 → ``None``（该轨迹不成样本）。
    """
    selected = getattr(trajectory, "selected_model_id", None)
    score = soft_correct(progress_signal, credit_importance)
    if selected is None or score is None:
        return None

    candidates = sorted(
        m for m in (getattr(trajectory, "ranked", ()) or ()) if m in config.MODEL_PROFILES
    )
    if selected not in candidates and selected in config.MODEL_PROFILES:
        candidates.append(selected)
    if len(candidates) < 2:
        return None

    features = routing_eval.route_features(record, candidates, skill_profile or {}, lam=lam)
    delays = {m: delay_for_candidate(trajectory, m, config.MODEL_PROFILES[m]) for m in candidates}
    corrects = {m: (score if m == selected else NEUTRAL_CORRECT) for m in candidates}
    values = train.compute_group_values(corrects, delays, w_q=w_q, w_d=w_d, lam=lam)

    return Query(
        prefix_id=str(trajectory.query_id),
        benchmark=str(record.get("benchmark", "")),
        model_ids=candidates,
        features=features,
        delays=delays,
        values=values,
    )


def build_update_queries(
    trajectories: Iterable[Any],
    records: Mapping[str, Mapping[str, object]],
    progress_by_query: Mapping[str, Any],
    credit_by_query: Mapping[str, float],
    *,
    lam: float = LAMBDA_DEFAULT,
    w_q: float = train.W_Q,
    w_d: float = train.W_D,
    skill_profile: Mapping[str, Mapping[str, float]] | None = None,
) -> list[Query]:
    """批量：轨迹 + 真实替代信号 → 排序样本列表（record 缺失 / 无信号 → 跳过）。"""
    queries: list[Query] = []
    for trajectory in trajectories:
        record = records.get(str(trajectory.query_id))
        if record is None:
            continue
        query = build_update_query(
            trajectory,
            record,
            progress_by_query.get(str(trajectory.query_id)),
            credit_by_query.get(str(trajectory.query_id)),
            lam=lam,
            w_q=w_q,
            w_d=w_d,
            skill_profile=skill_profile,
        )
        if query is not None:
            queries.append(query)
    return queries


# ---------------------------------------------------------------- 对照评测

def mean_ndcg(model: ScoreNet, queries: Sequence[Query]) -> float:
    """模型在 ``queries`` 上的平均 NDCG（vs 软 V 理想排序；空集返回 NaN）。"""
    if not queries:
        return float("nan")
    total = 0.0
    for query in queries:
        order = train.predict_order(model, query)
        total += train.ndcg(order, query.values)
    return total / len(queries)


def passes_gate(old_ndcg: float, new_ndcg: float) -> bool:
    """防退化硬门：``new_ndcg >= old_ndcg`` 才放行（容 1e-9 浮点噪声）。"""
    return new_ndcg + 1e-9 >= old_ndcg


# ---------------------------------------------------------------- 版本化下发

def default_versions_dir() -> Path:
    """score 权重版本目录：``AGENTROUTER_SCORE_VERSIONS_DIR`` 或 ``~/.cache/agentrouter/score_versions``。"""
    override = os.environ.get(VERSIONS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "score_versions"


class VersionedStore:
    """score 权重版本化存放：``v0001.pt`` 陈旧不可变，``manifest.json`` 记当前版本。

    - ``current_version``：读 manifest 的 ``current``，缺失时回退扫描 ``v<num>.pt``；
    - ``load_current``：加载当前版本的 ``state_dict``（无任何版本时为 ``None``）；
    - ``deploy``：写入 ``v<next>.pt`` 并把 ``current`` 指向它，返回新版本号。
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root) if root is not None else default_versions_dir()

    @property
    def root(self) -> Path:
        return self._root

    def _manifest(self) -> Path:
        return self._root / "manifest.json"

    def current_version(self) -> int | None:
        manifest = self._manifest()
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                version = data.get("current")
                if isinstance(version, int) and version >= 0:
                    return version
            except (ValueError, OSError, json.JSONDecodeError):
                pass
        versions = [
            int(m.group(1))
            for p in self._root.glob("v[0-9]*.pt")
            if (m := re.match(r"v(\d+)\.pt", p.name))
        ]
        return max(versions) if versions else None

    def load_current(self) -> dict[str, torch.Tensor] | None:
        version = self.current_version()
        if version is None:
            return None
        path = self._root / f"v{version:04d}.pt"
        return torch.load(path) if path.is_file() else None

    def deploy(self, state_dict: Mapping[str, torch.Tensor]) -> int:
        next_version = (self.current_version() or 0) + 1
        self._root.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, self._root / f"v{next_version:04d}.pt")
        self._manifest().write_text(
            json.dumps({"current": next_version}, ensure_ascii=False), encoding="utf-8"
        )
        return next_version


# ---------------------------------------------------------------- 更新闭环

@dataclass(frozen=True, slots=True)
class UpdateOutcome:
    """一次在线更新的结果。

    - ``version``：下发的新版本号；未下发为 ``None``；
    - ``deployed``：是否通过防退化门并下发；
    - ``old_ndcg`` / ``new_ndcg``：held-out 上旧/新权重的平均 NDCG；
    - ``gate_reason``：防退化拦截时的一句话原因（通过时为空）。
    """

    version: int | None
    deployed: bool
    train_queries: int
    test_queries: int
    old_ndcg: float | None
    new_ndcg: float | None
    gate_reason: str


def run_online_update(
    queries: Sequence[Query],
    *,
    store: VersionedStore | None = None,
    init_state: Mapping[str, torch.Tensor] | None = None,
    epochs: int = train.DEFAULT_EPOCHS,
    lr: float = train.DEFAULT_LR,
    seed: int = train.DEFAULT_SEED,
    train_frac: float = train.DEFAULT_TRAIN_FRAC,
    holdout_seed: int = train.DEFAULT_SEED,
) -> UpdateOutcome:
    """「替代信号样本 → 精调 → 新/旧对照 → 版本化下发」闭环。

    - 按 query（prefix）划分 train / held-out（复用 ``train.split_prefixes``，不按模型行泄漏）；
    - 旧权重 ``init_state``（当前部署版本）→ 精调新权重（复用 ``train.train_score_net``）；
    - held-out 上 ``new_ndcg >= old_ndcg`` 才下发（防退化硬门），否则拦截；
    - ``store`` 给定且通过 → 版本化下发（``store.deploy``）。
    """
    if not queries:
        return UpdateOutcome(None, False, 0, 0, None, None, "无可用替代信号训练样本，未精调")

    prefix_ids = [q.prefix_id for q in queries]
    train_ids, test_ids = train.split_prefixes(prefix_ids, holdout_seed, train_frac)
    train_queries = [q for q in queries if q.prefix_id in train_ids]
    test_queries = [q for q in queries if q.prefix_id in test_ids]
    if not test_queries:
        return UpdateOutcome(
            None, False, len(train_queries), 0, None, None,
            "held-out 为空（样本过少），无法对照，不下发",
        )
    if not train_queries:
        return UpdateOutcome(
            None, False, 0, len(test_queries), None, None,
            "精调样本为空，无法精调，不下发",
        )

    torch.manual_seed(seed)
    new_model = train.train_score_net(
        train_queries, epochs=epochs, lr=lr, seed=seed, init_state=init_state
    )
    new_ndcg = mean_ndcg(new_model, test_queries)

    if init_state is None:
        # 冷启动：无当前部署权重，「vs 当前部署」的对照对象不存在；防退化门无意义。
        # 直接下发首版，old_ndcg 记 None（诚实表示无基线），而不是拿随机网络冒充旧权重
        # 做「精调 vs 随机」的假对照。
        version = store.deploy(new_model.state_dict()) if store is not None else None
        return UpdateOutcome(
            version, True, len(train_queries), len(test_queries), None, new_ndcg, ""
        )

    old_model = ScoreNet()
    old_model.load_state_dict(init_state)
    old_ndcg = mean_ndcg(old_model, test_queries)

    if not passes_gate(old_ndcg, new_ndcg):
        return UpdateOutcome(
            None, False, len(train_queries), len(test_queries), old_ndcg, new_ndcg,
            "新权重在 held-out 上退化（NDCG 下降），防退化门拦下，不下发",
        )

    version = store.deploy(new_model.state_dict()) if store is not None else None
    return UpdateOutcome(
        version, True, len(train_queries), len(test_queries), old_ndcg, new_ndcg, ""
    )


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m online_update",
        description="M2 在线更新：替代信号 → 精调 score → 新/旧对照 → 版本化下发。",
    )
    parser.add_argument(
        "--trajectories-path", default=None,
        help="轨迹 JSONL 路径（默认走 trajectory_store）。",
    )
    parser.add_argument("--progress-path", default=None, help="wpm progress.jsonl 路径（默认走 wpm）。")
    parser.add_argument("--credit-path", default=None, help="self_credit credit.jsonl 路径（默认走 self_credit）。")
    parser.add_argument("--versions-dir", default=None, help="score 权重版本目录（默认 ~/.cache/agentrouter/score_versions）。")
    parser.add_argument("--base-state", default=None, help="旧权重 state_dict（覆盖已部署版本，冷启动调试用）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（追问 question_bank 取上下文特征）。")
    parser.add_argument("--lam", type=float, default=LAMBDA_DEFAULT, help="λ 延迟惩罚系数（默认 1）。")
    parser.add_argument("--w-q", type=float, default=train.W_Q, help="质量权重 w_q。")
    parser.add_argument("--w-d", type=float, default=train.W_D, help="时延权重 w_d。")
    parser.add_argument("--epochs", type=int, default=100, help="精调轮数（从旧权重出发，宜少于从零训练）。")
    parser.add_argument("--lr", type=float, default=0.01, help="精调学习率。")
    parser.add_argument("--seed", type=int, default=0, help="精调随机种子。")
    parser.add_argument("--train-frac", type=float, default=train.DEFAULT_TRAIN_FRAC, help="held-out 训练占比。")
    parser.add_argument("--holdout-seed", type=int, default=0, help="train/held-out 划分随机种子。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要读轨迹/进度/credit 文件（保持库函数可无 IO 单测）。
    from self_credit import default_credit_path
    from trajectory_store import TrajectoryStore, default_trajectory_path
    from wpm import default_progress_path

    trajectories_path = Path(args.trajectories_path) if args.trajectories_path else default_trajectory_path()
    progress_path = Path(args.progress_path) if args.progress_path else default_progress_path()
    credit_path = Path(args.credit_path) if args.credit_path else default_credit_path()

    trajectories = TrajectoryStore(trajectories_path).load()
    progress_by = load_progress_signals(progress_path)
    credit_by = load_credit_importance(credit_path)
    records = train.load_records(data_dir=args.data_dir)

    queries = build_update_queries(
        trajectories, records, progress_by, credit_by,
        lam=args.lam, w_q=args.w_q, w_d=args.w_d,
    )

    store = VersionedStore(args.versions_dir)
    init_state = store.load_current()
    if init_state is None and args.base_state:
        init_state = torch.load(args.base_state)

    print(f"trajectories_path : {trajectories_path}")
    print(f"progress_path     : {progress_path}")
    print(f"credit_path       : {credit_path}")
    print(f"versions_dir      : {store.root}")
    print(f"轨迹数           : {len(trajectories)}")
    print(f"有 WPM 信号      : {len(progress_by)}")
    print(f"有 credit 信号   : {len(credit_by)}")
    print(f"当前部署版本     : {store.current_version() if store.current_version() is not None else '无（冷启动）'}")
    print(f"构造训练样本数   : {len(queries)}")

    outcome = run_online_update(
        queries,
        store=store,
        init_state=init_state,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        train_frac=args.train_frac,
        holdout_seed=args.holdout_seed,
    )

    print(f"\n===== 在线更新结果 =====")
    print(f"精调样本(train)   : {outcome.train_queries}")
    print(f"held-out(test)    : {outcome.test_queries}")
    if outcome.old_ndcg is not None:
        print(f"旧权重 held-out NDCG : {outcome.old_ndcg:.4f}")
        print(f"新权重 held-out NDCG : {outcome.new_ndcg:.4f}")
    if outcome.deployed:
        print(f"下发              : 通过（防退化门）→ 版本 v{outcome.version:04d}")
    else:
        print(f"下发              : 未下发（{outcome.gate_reason}）")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())