"""M2 轨迹采集管道 trajectory_store.py（docs/M2-详细设计.md §3/§4，工单 M2-①）。

M2 是「开放域无 GT」阶段，前置是采集「真实用户 query 在云侧模型上跑出的轨迹」。
本模块把 M1 的路由流水线（打分 → 选模型 → 执行）挂上采集点，攒出轨迹并落盘/上报：

- **轨迹 schema**：一条轨迹 = (query 上下文, 选中模型, 模型输出, 延迟, 结果)，
  另附打分排序（ranked + scores）、选中设备、是否上云等路由细节；「结果」暂只记
  原始输出（correct 由 M2-②③ 的替代信号再标，``correct`` 字段预留）。
- **复用 M1，不新写执行逻辑**：采集点就是 :func:`routing_eval.run_route`（打分 →
  :class:`agent.InstanceSelector` 选模型 → :class:`agent.Agent` 执行）的返回值，
  :class:`TrajectoryCollector` 只做字段搬运，不重写执行。
- **严禁 mock 采集**：执行走 :class:`device_env.CloudModelExecutor`（真实云侧 API，
  key 由 :func:`config.load_secrets` 读），轨迹要真。
- **落盘 + 上报**：轨迹以 JSONL 增量追加落盘（断点续存，已落盘 query 跳过）；
  :class:`TrajectoryReporter` 是「批量上报」抽象接口（可 fake，真实目标 M2 后续工单接），
  默认 :class:`NoopReporter` 只计数不真发。
- **隐私（守弱红线 6）**：轨迹的 ``context``/``output`` 是真实用户 query 与模型输出，
  落盘与上报前必经可注入的脱敏钩子（默认 :func:`default_redactor` 掩码 PII/密钥形态），
  并有 TTL 保留约定（默认 ``30`` 天，过期行由 :meth:`TrajectoryStore.prune_expired` 清理）。
  完整隐私与留存策略见 ``docs/轨迹隐私与留存策略.md``。

用法：``python -m trajectory_store --limit 1``（离线训 score 网络 + 真实 API 跑 1 条前缀）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import routing_eval
from agent import InstanceSelector
from interfaces import ModelExecutor, RemoteChannel

# 环境变量：覆盖 trajectories.jsonl 的默认落盘路径（仓库外，不进 git）。
TRAJECTORY_ENV = "AGENTROUTER_TRAJECTORY_PATH"

# 每攒多少条轨迹批量上报一次（真实上报目标 M2 后续工单接；现在只是 flush 节奏）。
DEFAULT_BATCH_SIZE = 8

# 隐私（守弱红线 6）：轨迹默认保留天数 + 环境变量覆盖（0 = 不自动清理，视为无限保留）。
RETENTION_DAYS_ENV = "AGENTROUTER_TRAJECTORY_RETENTION_DAYS"
DEFAULT_RETENTION_DAYS = 30


def utc_now_iso() -> str:
    """当前 UTC 时间的 ISO 字符串（轨迹采集时间戳）。"""
    return datetime.now(timezone.utc).isoformat()


def default_trajectory_path() -> Path:
    """trajectories.jsonl 默认路径：``AGENTROUTER_TRAJECTORY_PATH`` 或 ``~/.cache/agentrouter/trajectories.jsonl``。"""
    override = os.environ.get(TRAJECTORY_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "trajectories.jsonl"


def default_retention_days() -> int:
    """默认保留天数：``AGENTROUTER_TRAJECTORY_RETENTION_DAYS``（非负整数）或 ``30``。

    ``0`` 表示不自动清理（无限保留，适配已取得用户同意并自有合规口径的部署）；
    非法/负值回退到默认 30 天。
    """
    raw = os.environ.get(RETENTION_DAYS_ENV)
    if raw is None:
        return DEFAULT_RETENTION_DAYS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_RETENTION_DAYS
    return value if value >= 0 else DEFAULT_RETENTION_DAYS


# ---------------------------------------------------------------- 轨迹 schema

@dataclass(frozen=True, slots=True)
class Trajectory:
    """一条轨迹 = (query 上下文, 选中模型, 模型输出, 延迟, 结果)。

    核心五字段对应 M2-详细设计 §4 的 schema；另附路由细节（打分排序/设备/上云），
    供 M2-②③ 从轨迹构造替代信号：

    - ``context``：query 上下文（router-visible 前缀组装成的文本）；
    - ``ranked`` / ``scores``：打分步骤（score 降序画像 id + 每档 score）；
    - ``selected_model_id`` / ``selected_device_id`` / ``is_cloud``：选模型步骤；
    - ``output`` / ``latency_ms``：执行步骤（模型原始输出 + 云侧实测延迟）；
    - ``result``：结果，暂只记原始输出（== ``output``）；
    - ``correct``：预留，M2-②③ 的替代信号再标（现在恒为 ``None``）。
    """

    query_id: str
    context: str
    ranked: tuple[str, ...]
    scores: Mapping[str, float]
    selected_model_id: str | None
    selected_device_id: str | None
    is_cloud: bool
    output: str | None
    latency_ms: float | None
    result: str | None
    correct: bool | None = None
    collected_at: str = ""


def trajectory_to_dict(trajectory: Trajectory) -> dict[str, Any]:
    """轨迹 → 可 JSON 序列化的 dict（落盘 JSONL 的一行）。"""
    return {
        "query_id": trajectory.query_id,
        "context": trajectory.context,
        "ranked": list(trajectory.ranked),
        "scores": dict(trajectory.scores),
        "selected_model_id": trajectory.selected_model_id,
        "selected_device_id": trajectory.selected_device_id,
        "is_cloud": trajectory.is_cloud,
        "output": trajectory.output,
        "latency_ms": trajectory.latency_ms,
        "result": trajectory.result,
        "correct": trajectory.correct,
        "collected_at": trajectory.collected_at,
    }


def trajectory_from_dict(data: Mapping[str, Any]) -> Trajectory:
    """dict（JSONL 一行）→ 轨迹（``scores`` 值回退为 float，容忍缺字段）。"""
    scores = data.get("scores") or {}
    return Trajectory(
        query_id=str(data.get("query_id") or ""),
        context=str(data.get("context") or ""),
        ranked=tuple(data.get("ranked") or ()),
        scores={str(k): float(v) for k, v in scores.items()},
        selected_model_id=data.get("selected_model_id"),
        selected_device_id=data.get("selected_device_id"),
        is_cloud=bool(data.get("is_cloud", False)),
        output=data.get("output"),
        latency_ms=data.get("latency_ms"),
        result=data.get("result"),
        correct=data.get("correct"),
        collected_at=str(data.get("collected_at") or ""),
    )


# ---------------------------------------------------------------- 脱敏（守弱红线 6）

# 默认脱敏钩子做「尽力而为」的敏感形态掩码：邮箱 / 密钥 token / 长数字串（银行卡、账号、
# 手机号等 ≥7 位数字）。它不保证穷尽（PII 识别本身是开放问题），真实部署应按自己的同意与
# 合规口径注入更强的 redactor，或仅在取得明确用户同意且本地处理时传 ``None`` 关闭脱敏。

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b")
_BEARER_RE = re.compile(r"\bBearer[\s]+[A-Za-z0-9._\-+=]{6,}\b", re.IGNORECASE)
_NAMED_KEY_RE = re.compile(
    r"\b(?:api[_-]?key|secret|token|password|authorization)[\s\"'=:]*[A-Za-z0-9._\-+/]{4,}",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![\d])\+?\d(?:[\s.\-()]*\d){6,}(?![\d])")


class Redactor(Protocol):
    """脱敏钩子接口：原文 → 脱敏后文本（幂等；空串原样返回）。"""

    def __call__(self, text: str) -> str:
        """对一段敏感文本脱敏，返回可安全落盘/上报的文本。"""
        ...


def default_redactor(text: str) -> str:
    """默认脱敏：掩码邮箱、密钥 token、长数字串（银行卡/账号/手机号），尽力最小化落盘内容。

    掩码是有损的：被命中片段整体替换为 ``[email]`` / ``[secret]`` / ``[number]`` 占位符，
    以便下游知道「此处曾有敏感值」。幂等（已掩码文本再跑不变）。
    """
    if not text:
        return text
    text = _EMAIL_RE.sub("[email]", text)
    text = _SK_KEY_RE.sub("[secret]", text)
    text = _BEARER_RE.sub("[secret]", text)
    text = _NAMED_KEY_RE.sub("[secret]", text)
    text = _NUMBER_RE.sub("[number]", text)
    return text


# ---------------------------------------------------------------- 上报抽象接口

class TrajectoryReporter(Protocol):
    """批量上报抽象接口（真实上报目标 M2 后续工单接；现在可 fake 注入单测）。"""

    def report(self, trajectories: Sequence[Trajectory]) -> int:
        """批量上报轨迹，返回成功上报条数。"""
        ...


class NoopReporter:
    """默认上报实现：只计数、不真发（真实上报目标 M2 后续工单接）。"""

    def report(self, trajectories: Sequence[Trajectory]) -> int:
        return len(trajectories)


# ---------------------------------------------------------------- 落盘存储

class TrajectoryStore:
    """轨迹本地追加落盘（断点续存）+ 批量上报。

    - ``append``：一条轨迹一行 JSONL 增量追加（边跑边写，中途崩溃不丢已采集轨迹）；
      写入前对 ``context``/``output``/``result`` 走 ``redactor`` 脱敏，明文不落盘；
    - ``flush``：把攒在内存的轨迹批量交给 reporter 上报并清空（上报同样先脱敏）；
    - ``load`` / ``existing_query_ids``：读回已落盘轨迹，供断点续存去重（已落盘的
      query 跳过，不重复跑真实 API）；
    - ``prune_expired``：按 ``retention_days`` 删除过期轨迹行（TTL 保留约定）。

    隐私参数：
    - ``redactor``：脱敏钩子，默认 :func:`default_redactor`；传 ``None`` 关闭脱敏
      （仅限已取得明确用户同意、且轨迹不出本机的部署）。
    - ``retention_days``：保留天数，默认 :func:`default_retention_days`（可经环境变量
      覆盖）；``0`` 表示不自动清理。
    """

    def __init__(
        self,
        path: Path | str | None = None,
        reporter: TrajectoryReporter | None = None,
        *,
        redactor: Redactor | None = default_redactor,
        retention_days: int | None = None,
    ) -> None:
        self._path = Path(path) if path is not None else default_trajectory_path()
        self._reporter: TrajectoryReporter = reporter if reporter is not None else NoopReporter()
        self._pending: list[Trajectory] = []
        self._redactor: Redactor | None = redactor
        retention = default_retention_days() if retention_days is None else retention_days
        if retention < 0:
            raise ValueError(f"retention_days 不能为负：{retention}")
        self._retention_days: int = retention

    @property
    def path(self) -> Path:
        """轨迹落盘路径。"""
        return self._path

    @property
    def retention_days(self) -> int:
        """保留天数（0 = 不自动清理）。"""
        return self._retention_days

    def _redact_trajectory(self, trajectory: Trajectory) -> Trajectory:
        """对轨迹的敏感文本字段（context/output/result）套用脱敏钩子；无钩子原样返回。"""
        if self._redactor is None:
            return trajectory
        redact = self._redactor
        return replace(
            trajectory,
            context=redact(trajectory.context),
            output=redact(trajectory.output) if trajectory.output is not None else None,
            result=redact(trajectory.result) if trajectory.result is not None else None,
        )

    def append(self, trajectory: Trajectory) -> None:
        """追加一条轨迹到 JSONL（一行一条，边跑边写；敏感字段先脱敏再落盘）。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = trajectory_to_dict(self._redact_trajectory(trajectory))
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
        self._pending.append(trajectory)

    def flush(self) -> int:
        """批量上报待报轨迹并清空；返回本次上报条数（上报内容先脱敏）。

        reporter 部分上报（返回条数 < 待报条数）时，只清掉已上报的前缀，未上报的
        保留待下次 ``flush`` 重试，不静默丢弃。
        """
        if not self._pending:
            return 0
        reported = self._reporter.report([self._redact_trajectory(t) for t in self._pending])
        if reported >= len(self._pending):
            self._pending.clear()
        else:
            del self._pending[: max(0, reported)]
        return reported

    def load(self) -> list[Trajectory]:
        """读回已落盘的全部轨迹（文件缺失视为空；半写/非法行跳过，保住其余轨迹）。"""
        trajectories: list[Trajectory] = []
        if not self._path.is_file():
            return trajectories
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 进程被 kill 留下的半写行 / 非法 JSON：跳过，断点续存不失效
                trajectories.append(trajectory_from_dict(record))
        return trajectories

    def existing_query_ids(self) -> set[str]:
        """已落盘轨迹的 query_id 集合（断点续存去重用）。"""
        return {t.query_id for t in self.load()}

    def prune_expired(self, now: datetime | None = None) -> int:
        """按 ``retention_days`` 删除超过保留期的轨迹行，返回删除条数（TTL 保留约定）。

        - ``now``：判定的当前时刻，默认 ``datetime.now(timezone.utc)``；
        - 按每行 ``collected_at``（ISO 8601 UTC）判定；缺时间戳/无法解析/损坏的行
          保守保留，不误删；重写走临时文件再原子替换。
        """
        if self._retention_days <= 0 or not self._path.is_file():
            return 0
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cutoff = now - timedelta(days=self._retention_days)

        kept: list[str] = []
        removed = 0
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                expired = False
                try:
                    collected_at = json.loads(line).get("collected_at")
                    if collected_at:
                        try:
                            ts = datetime.fromisoformat(collected_at)
                            if ts.tzinfo is None:
                                ts = ts.replace(tzinfo=timezone.utc)
                            expired = ts < cutoff
                        except ValueError:
                            expired = False
                except json.JSONDecodeError:
                    expired = False
                if expired:
                    removed += 1
                else:
                    kept.append(line)

        if removed:
            tmp = self._path.with_name(self._path.name + ".tmp")
            tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
            tmp.replace(self._path)
        return removed


# ---------------------------------------------------------------- 采集点

class TrajectoryCollector:
    """把 M1 路由流水线「打分 → 选模型 → 执行」结果采集成一条轨迹。

    复用 :func:`routing_eval.run_route`（不新写执行逻辑），只把其
    :class:`routing_eval.RoutingResult` 的每步字段搬运成 :class:`Trajectory`
    交给 store：ranked/scores = 打分、selected = 选模型、output/latency = 执行。
    """

    def __init__(
        self,
        model: Any,
        skill_profile: Mapping[str, Mapping[str, float]],
        selector: InstanceSelector,
        channel: RemoteChannel,
        executor: ModelExecutor,
        store: TrajectoryStore,
        *,
        model_ids: Sequence[str] | None = None,
    ) -> None:
        self._model = model
        self._skill_profile = skill_profile
        self._selector = selector
        self._channel = channel
        self._executor = executor
        self._store = store
        self._model_ids = model_ids

    @property
    def store(self) -> TrajectoryStore:
        return self._store

    def collect(
        self, record: Mapping[str, Any], prev_correct: bool | None = None
    ) -> Trajectory:
        """对一条前缀跑「打分 → 选模型 → 执行」，采集成轨迹并落盘。

        执行走注入的 channel/executor（真实运行用 :class:`device_env.CloudModelExecutor`，
        单测注入 fake）；执行失败（channel/executor 抛异常）原样上抛，本 query 不落盘，
        供上层重试（断点续存）。
        """
        result = routing_eval.run_route(
            self._model,
            record,
            self._skill_profile,
            self._selector,
            self._channel,
            self._executor,
            prev_correct=prev_correct,
            model_ids=self._model_ids,
        )
        trajectory = Trajectory(
            query_id=result.prefix_id,
            context=routing_eval.assemble_context(record),
            ranked=result.ranked,
            scores=result.scores,
            selected_model_id=result.selected_model_id,
            selected_device_id=result.selected_device_id,
            is_cloud=result.is_cloud,
            output=result.output,
            latency_ms=result.latency_ms,
            result=result.output,  # 结果暂只记原始输出
            collected_at=utc_now_iso(),
        )
        self._store.append(trajectory)
        return trajectory


# ---------------------------------------------------------------- 批量采集

@dataclass(frozen=True, slots=True)
class CollectionSummary:
    """一次 collect_trajectories 的统计结果。"""

    trajectories_path: str
    prefixes: int
    collected: int
    skipped: int
    reported: int


def collect_trajectories(
    collector: TrajectoryCollector,
    records: Iterable[Mapping[str, Any]],
    *,
    resume: bool = True,
    limit: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> CollectionSummary:
    """把 ``records`` 逐条走「打分 → 选模型 → 执行」采集成轨迹，落盘 + 分批上报。

    - ``resume``：跳过 store 里已落盘的 query_id（断点续存，不重复跑真实 API）；
    - ``limit``：只处理前 N 条（先跑一小段子集）；
    - ``batch_size``：每攒 batch_size 条上报一次（轨迹本身已逐条落盘，flush 只影响上报）。

    单条采集抛异常（真实 API 失败）时中断并原样上抛；已落盘轨迹不丢，重跑会自动跳过。
    """
    done = collector.store.existing_query_ids() if resume else set()
    record_list = list(records)
    if limit is not None:
        record_list = record_list[:limit]

    collected = 0
    skipped = 0
    reported = 0
    for record in record_list:
        query_id = routing_eval.record_id(record)
        if resume and query_id in done:
            skipped += 1
            continue
        collector.collect(record)
        collected += 1
        done.add(query_id)
        if batch_size and collected % batch_size == 0:
            reported += collector.store.flush()
    reported += collector.store.flush()

    return CollectionSummary(
        trajectories_path=str(collector.store.path),
        prefixes=len(record_list),
        collected=collected,
        skipped=skipped,
        reported=reported,
    )


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m trajectory_store",
        description="M2 轨迹采集管道：真实 query → 云侧模型 → 轨迹 + 落盘/上报。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只采集前 N 条前缀（真实 API 一次/条；先用小 N 验证管道）。",
    )
    parser.add_argument(
        "--trajectories-path",
        default=None,
        help=f"轨迹 JSONL 落盘路径（默认 {default_trajectory_path()}，或环境变量 AGENTROUTER_TRAJECTORY_PATH）。",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=None,
        help=(
            "轨迹保留天数（默认 30，或环境变量 AGENTROUTER_TRAJECTORY_RETENTION_DAYS）；"
            "0 = 不自动清理。每次采集前清理过期行。"
        ),
    )
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录。")
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径（默认走 evaluator）。")
    parser.add_argument("--epochs", type=int, default=200, help="score 网络训练轮数（离线，秒级）。")
    parser.add_argument("--lr", type=float, default=0.05, help="score 网络学习率。")
    parser.add_argument("--seed", type=int, default=0, help="score 网络训练随机种子。")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="批量上报条数。")
    parser.add_argument("--no-resume", action="store_true", help="无视已落盘轨迹，从头重采（会重复跑真实 API）。")
    parser.add_argument("--timeout", type=float, default=None, help="单次调用超时秒数（默认 scoring_pipeline 45s）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要数据加载 + 训练 + 真实执行接线，库/单测用法不碰这些。
    from device_env import CloudModelExecutor, CloudRemoteChannel, StaticDeviceRegistry
    from scoring_pipeline import DEFAULT_TIMEOUT_S
    import skill_eval
    import train

    # 离线准备：answer_table + records + score 网络（不碰 API）。
    answer_table = train.load_answer_table(args.runs_path, args.verdicts_path)
    records = train.load_records(data_dir=args.data_dir)

    benchmark_of = {p: records[p].get("benchmark", "") for p in records}
    skill_profile = skill_eval.build_skill_profile(answer_table, benchmark_of)
    queries = train.build_queries(answer_table, records, skill_profile)
    if not queries:
        print("没有含 correct 的 prefix，无法训练 score 网络；请先跑 M1 ④a④b 产出 runs/verdicts。")
        return 0
    model = train.train_score_net(queries, epochs=args.epochs, lr=args.lr, seed=args.seed)

    # 采集接线：复用 M1 路由流水线，执行走真实云侧 API（严禁 mock）。
    selector = InstanceSelector(StaticDeviceRegistry())
    executor = CloudModelExecutor(timeout=args.timeout if args.timeout is not None else DEFAULT_TIMEOUT_S)
    channel = CloudRemoteChannel(executor=executor)
    store = TrajectoryStore(args.trajectories_path, retention_days=args.retention_days)
    # 隐私（守弱红线 6）：每次采集前按保留约定清理过期轨迹行（TTL）。
    pruned = store.prune_expired()
    if pruned:
        print(f"清理过期轨迹      : {pruned}")
    collector = TrajectoryCollector(model, skill_profile, selector, channel, executor, store)

    summary = collect_trajectories(
        collector,
        records.values(),
        resume=not args.no_resume,
        limit=args.limit,
        batch_size=args.batch_size,
    )

    print(f"trajectories_path : {summary.trajectories_path}")
    print(f"候选前缀数        : {summary.prefixes}")
    print(f"本次采集          : {summary.collected}")
    print(f"跳过（已落盘）    : {summary.skipped}")
    print(f"批量上报          : {summary.reported}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
