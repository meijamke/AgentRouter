"""M3-⑨ OOD 采数 collector 骨架（docs/M3真机执行前剩余前置-最短路径工单拆分.md §2.5）。

把「operator 在设备上采数」这一步的**编排控制流**写成一个纯逻辑模块：对每条 OOD 评测
记录，读 ⑧ 摸底报告的 ``edge_executable``，跑三条基线（路由 / 全用最强 / 三档候选），
用 ``judge_execution``（或 ``evaluator``）判分，落成 :class:`ood_eval.OodRunRecord`
8 字段 JSONL，供 ``python -m ood_eval --runs`` 读回出指标。

三条基线（对应 OodRunRecord 的字段语义）：

1. **路由（routed）**：``route(record, edge_executable) -> RouteDecision`` 决定是否上云；
   按决策执行目标（云或某档端侧）→ judge → ``routed_to_cloud`` / ``routed_outcome``；
2. **全用最强（strong）**：固定最强档——端侧能执行则跑端侧 strong，端侧不能执行则自然
   上云兜底 → judge → ``strong_outcome``；
3. **三档候选（candidates）**：weak/medium/strong 三档端侧各跑一次 → judge →
   ``candidate_outcomes``（随机基线，缺档写 null）。

**纯编排（红线）**：本模块不 import 真机/星闪/真实 API 客户端，``route`` / ``execute``
都是注入的 seam（单测注入 fake 验控制流）。真实采数由 operator 在设备上后台跑
（AGENTS.md §7），把真实路由（⑦ 重训权重 + 实例选择）与真实端侧/云执行注入进
:func:`collect_records` 即可。**采不到 / 缺档一律如实写 null，不伪造结果**：
执行失败 / judge 失败 / 边缘无法判定（``edge_executable=None``）都不硬造 bool。

用法（验证控制流，不碰真机/真实 API）：:

.. code-block:: bash

    python -m ood_collector --records all.jsonl --executable edge_report.json \
        --out ood_runs.jsonl --fake        # fake 注入，验控制流 + 落盘 + ood_eval 读回
    python -m ood_eval --runs ood_runs.jsonl   # 读回出指标

真实采数（operator 在设备上写一段注入真实 route/execute 的 driver，参考:mod:`routing_eval`
与 :mod:`real_env`）::

    from ood_collector import collect_records, write_run_records
    # route = ...（⑦ 重训后的打分 + InstanceSelector）；execute = ...（端侧/云真实执行）
    summary = collect_records(records, executable_by_record, route=route, execute=execute)
    write_run_records(summary.records, "ood_runs.jsonl")
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from execution_agent import judge_execution
from ood_eval import GSM8K_BENCHMARK, OodRunRecord, TIERS, judge_gsm8k_answer, record_identity
from storage import iter_jsonl

# ---------------------------------------------------------------- 常量

# 目标类型。
CLOUD_KIND = "cloud"
EDGE_KIND = "edge"

# 最强档（「全用最强」基线用；TIERS 末尾即 strong，但语义上显式点名）。
STRONG_TIER = "strong"

# 采数输出 JSONL 路径环境变量（同其它 pipeline 的 ~/.cache/agentrouter 惯例）。
OUT_ENV = "AGENTROUTER_OOD_RUNS"


# ---------------------------------------------------------------- 目标与结果

@dataclass(frozen=True, slots=True)
class RunTarget:
    """一次执行的**目标**：上云，或端侧某档（weak/medium/strong）。"""

    kind: str  # CLOUD_KIND | EDGE_KIND
    tier: str | None = None  # kind == EDGE_KIND 时的档位

    @property
    def is_cloud(self) -> bool:
        return self.kind == CLOUD_KIND


def cloud_target() -> RunTarget:
    """上云目标。"""
    return RunTarget(kind=CLOUD_KIND)


def edge_target(tier: str) -> RunTarget:
    """端侧某档目标。"""
    return RunTarget(kind=EDGE_KIND, tier=tier)


@dataclass(frozen=True, slots=True)
class RunResult:
    """一次执行的产物：``status != "ok"`` 表示执行失败（超时/端点不可达等）。"""

    status: str  # "ok" | "error"
    raw_output: str = ""
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    latency_ms: float | None = None
    error: str = ""


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """路由决策：是否上云；不上云时落在哪一档端侧（``tier``）。"""

    to_cloud: bool
    tier: str | None = None  # to_cloud=False 时的端侧档位（None 回落最强档）


@dataclass
class CollectSummary:
    """一次采数的汇总（``records`` 是本次产出的合法 OodRunRecord 列表）。"""

    total: int = 0                   # 输入的记录条数
    collected: int = 0               # 产出合法 OodRunRecord 的条数
    skipped_undetermined: int = 0    # edge_executable 缺失/None → 无法判定，如实跳过
    errored: int = 0                 # 路由异常 / 记录缺 benchmark 等无法成行
    records: list[OodRunRecord] = field(default_factory=list)


# ---------------------------------------------------------------- 注入 seam 类型

# (record, edge_executable) -> RouteDecision：路由决策（读 edge_executable 后的决策）。
RouteFn = Callable[[Mapping[str, Any], bool], RouteDecision]
# (record, RunTarget) -> RunResult：执行（端侧某档 / 云）。真实实现由 operator 注入。
ExecuteFn = Callable[[Mapping[str, Any], RunTarget], RunResult]
# (record, RunResult) -> bool | None：判分。默认走 execution_agent 真执行（gsm8k 确定性）。
JudgeFn = Callable[[Mapping[str, Any], RunResult], bool | None]


# ---------------------------------------------------------------- 判分（默认真判）

def default_judge(record: Mapping[str, Any], result: RunResult) -> bool | None:
    """默认判分：gsm8k 确定性数值判分，其余执行型走 :func:`execution_agent.judge_execution`。

    - ``result.status != "ok"`` → ``None``（执行失败，判不了）；
    - gsm8k：预测 vs 参考的最终数值答案等价（确定性、离线）；
    - swebench/bfcl/pinchbench：本地真执行（缺 materialized 数据 / 缺 bfcl-eval 时
      如实返回 ``correct=None``，不伪造）。
    """
    if result.status != "ok":
        return None
    benchmark = str(record.get("benchmark") or "").lower()
    if benchmark == GSM8K_BENCHMARK:
        return judge_gsm8k_answer(
            result.raw_output or "", str(record.get("reference_answer") or "")
        )
    return judge_execution(
        benchmark,
        record=record,
        raw_output=result.raw_output or "",
        tool_calls=list(result.tool_calls),
    ).correct


# ---------------------------------------------------------------- 编排

def _sanitize_latency(value: Any) -> float | None:
    """时延字段只保留非负有限数值，其余（缺失/负数/NaN/Inf）一律 None（诚实红线）。"""
    if value is None:
        return None
    try:
        latency = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(latency) or latency < 0:
        return None
    return latency


def _run_and_judge(
    record: Mapping[str, Any],
    target: RunTarget,
    execute: ExecuteFn,
    judge: JudgeFn,
) -> tuple[bool | None, float | None]:
    """执行一个目标并判分，返回 ``(outcome, latency_ms)``。

    执行抛异常 / 状态非 ok / judge 抛异常 / judge 返回非 bool 时，``outcome`` 一律
    ``None``（采不到 / 缺档如实写 null，不伪造）。
    """
    try:
        result = execute(record, target)
    except Exception:  # noqa: BLE001 - 执行异常统一记「未采」，不中断整批
        return None, None
    if not isinstance(result, RunResult):
        return None, None
    latency = _sanitize_latency(result.latency_ms)
    if result.status != "ok":
        return None, latency
    try:
        outcome = judge(record, result)
    except Exception:  # noqa: BLE001 - 判分异常统一记「未判」，不伪造
        return None, latency
    return (outcome if isinstance(outcome, bool) else None), latency


def collect_records(
    records: Sequence[Mapping[str, Any]],
    executable_by_record: Mapping[str, bool | None],
    *,
    route: RouteFn,
    execute: ExecuteFn,
    judge: JudgeFn | None = None,
    tiers: Sequence[str] = TIERS,
) -> CollectSummary:
    """对每条 OOD 记录跑「读 edge_executable + 三基线 + judge」并产 OodRunRecord。

    - ``edge_executable`` 缺失 / None（⑧ 摸底无法判定）→ 该条如实跳过，计入
      ``skipped_undetermined``，不硬造 True/False；
    - 路由异常 / 缺 benchmark → 计入 ``errored``，跳过；
    - 三条基线各自独立：执行失败 / judge 失败只影响对应字段（写 null），不连坐整条。

    纯编排：``route`` / ``execute`` / ``judge`` 全部注入；默认 ``judge`` 走
    :func:`default_judge`（execution_agent 真执行 + gsm8k 确定性判分）。
    """
    judge = judge or default_judge
    strong_tier = tiers[-1] if tiers else STRONG_TIER
    summary = CollectSummary()

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            summary.total += 1
            summary.errored += 1
            continue
        summary.total += 1

        rid = record_identity(record, index)
        benchmark = str(record.get("benchmark") or "").strip()
        edge_executable = executable_by_record.get(rid)
        if edge_executable is None:
            summary.skipped_undetermined += 1
            continue
        if not isinstance(edge_executable, bool) or not benchmark:
            summary.errored += 1
            continue

        # ---- 路由基线 ----
        try:
            decision = route(record, edge_executable)
        except Exception:  # noqa: BLE001 - 路由异常无法成行，记 errored 跳过
            summary.errored += 1
            continue
        if isinstance(decision, bool):
            decision = RouteDecision(to_cloud=decision)
        if not isinstance(decision, RouteDecision):
            summary.errored += 1
            continue
        routed_to_cloud = bool(decision.to_cloud)
        if routed_to_cloud:
            routed_target = cloud_target()
        else:
            tier = decision.tier if decision.tier in tiers else strong_tier
            routed_target = edge_target(tier)
        routed_outcome, routed_latency = _run_and_judge(record, routed_target, execute, judge)

        # ---- 全用最强基线（端侧能执行则跑端侧 strong，否则自然上云兜底）----
        strong_target = edge_target(strong_tier) if edge_executable else cloud_target()
        strong_outcome, strong_latency = _run_and_judge(record, strong_target, execute, judge)

        # ---- 三档候选基线（随机基线，缺档写 null）----
        candidates: dict[str, bool | None] = {}
        for tier in tiers:
            outcome, _ = _run_and_judge(record, edge_target(tier), execute, judge)
            candidates[tier] = outcome

        summary.collected += 1
        summary.records.append(
            OodRunRecord(
                record_id=rid,
                benchmark=benchmark,
                edge_executable=edge_executable,
                routed_to_cloud=routed_to_cloud,
                routed_outcome=routed_outcome,
                strong_outcome=strong_outcome,
                candidate_outcomes=candidates,
                routed_latency_ms=routed_latency,
                strong_latency_ms=strong_latency,
            )
        )
    return summary


# ---------------------------------------------------------------- 序列化 / 落盘

def record_to_dict(record: OodRunRecord) -> dict[str, Any]:
    """OodRunRecord → 8 字段 dict（与 ood_eval.load_run_records / normalize_record 对齐）。"""
    return {
        "record_id": record.record_id,
        "benchmark": record.benchmark,
        "edge_executable": record.edge_executable,
        "routed_to_cloud": record.routed_to_cloud,
        "routed_outcome": record.routed_outcome,
        "strong_outcome": record.strong_outcome,
        "candidate_outcomes": dict(record.candidate_outcomes),
        "routed_latency_ms": record.routed_latency_ms,
        "strong_latency_ms": record.strong_latency_ms,
    }


def write_run_records(
    records: Sequence[OodRunRecord],
    path: Path | str,
    *,
    resume: bool = True,
) -> int:
    """把 OodRunRecord 追加写进 JSONL（``resume`` 时跳过已存在的 record_id，幂等续跑）。

    返回本次实际写入的行数。边写边 flush，进程中断不丢已完成的记录（断点续跑，
    AGENTS.md §7）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if resume and path.is_file():
        done = {str(r.get("record_id") or "") for r in iter_jsonl(path)}
    written = 0
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            if resume and record.record_id in done:
                continue
            f.write(json.dumps(record_to_dict(record), ensure_ascii=False) + "\n")
            f.flush()
            done.add(record.record_id)
            written += 1
    return written


def default_runs_path() -> Path:
    """采数输出默认路径：``AGENTROUTER_OOD_RUNS`` 或 ``~/.cache/agentrouter/ood_runs.jsonl``。"""
    override = os.environ.get(OUT_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "ood_runs.jsonl"


# ---------------------------------------------------------------- 输入读取

def load_records(path: Path | str) -> list[dict[str, Any]]:
    """读 OOD 记录 JSONL（materialize 输出 / 任意记录源；缺失文件抛错，坏行抛错）。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 OOD 记录文件：{path}")
    return iter_jsonl(path, on_bad_line="raise")


def load_executable_map(path: Path | str) -> dict[str, bool | None]:
    """读 ⑧ 摸底报告的 ``edge_executable`` 映射。

    接受两种形态：⑧ 报告的完整 JSON（含 ``edge_executable_by_record`` 键）或纯
    ``{record_id: bool | null}`` 对象。值只认 bool / null，其余抛错（不猜）。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 ⑧ 摸底报告：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    mapping = (
        data.get("edge_executable_by_record")
        if "edge_executable_by_record" in data
        else data
    )
    if not isinstance(mapping, dict):
        raise ValueError(f"{path} 缺少 edge_executable_by_record 对象")
    out: dict[str, bool | None] = {}
    for key, value in mapping.items():
        if value is None or isinstance(value, bool):
            out[str(key)] = value
        else:
            raise ValueError(f"edge_executable 值必须是 bool 或 null：{key!r}={value!r}")
    return out


# ---------------------------------------------------------------- fake（控制流验证）

def _stable_bucket(text: str) -> int:
    """字符串 → 稳定非负整数桶（跨进程确定，不用 py 的随机 hash）。"""
    h = 0
    for ch in text:
        h = (h * 131 + ord(ch)) & 0x7FFFFFFF
    return h


def fake_route(record: Mapping[str, Any], edge_executable: bool) -> RouteDecision:
    """fake 路由：端侧能执行 → 留端侧 strong；不能执行 → 正确上云。仅验控制流。"""
    if edge_executable:
        return RouteDecision(to_cloud=False, tier=STRONG_TIER)
    return RouteDecision(to_cloud=True)


def fake_execute(record: Mapping[str, Any], target: RunTarget) -> RunResult:
    """fake 执行：按 (record_id, 目标) 稳定产出 ok 结果 + 时延。仅验控制流。"""
    key = f"{record_identity(record, 0)}|{target.kind}|{target.tier or ''}"
    bucket = _stable_bucket(key)
    return RunResult(
        status="ok",
        raw_output=f"fake:{key}",
        latency_ms=100.0 + (bucket % 10) * 10.0,
    )


def fake_judge(record: Mapping[str, Any], result: RunResult) -> bool | None:
    """fake 判分：按 (record_id, 输出) 稳定产出 bool。仅验控制流。"""
    if result.status != "ok":
        return None
    key = f"{record_identity(record, 0)}|{result.raw_output}"
    return _stable_bucket(key) % 4 != 0  # ~3/4 为 True，确定性


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ood_collector",
        description="M3-⑨ OOD 采数 collector 骨架：读 edge_executable + 三基线 + judge 落 OodRunRecord。",
    )
    parser.add_argument("--records", required=True, help="OOD 记录 JSONL（materialize 输出等）。")
    parser.add_argument("--executable", required=True, help="⑧ 摸底报告 JSON（含 edge_executable_by_record）。")
    parser.add_argument("--out", default=None, help="采数输出 JSONL（默认 AGENTROUTER_OOD_RUNS 或 ~/.cache/agentrouter/ood_runs.jsonl）。")
    parser.add_argument("--limit", type=int, default=None, help="只采前 N 条记录（小段验证）。")
    parser.add_argument("--fake", action="store_true", help="注入 fake route/execute/judge 验控制流（不碰真机/真实 API）。")
    parser.add_argument("--no-resume", action="store_true", help="无视输出里已有 record_id，全量重写。")
    return parser


def _main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.fake:
        raise SystemExit(
            "真实采数需注入 route/execute（⑦ 重训路由 + 端侧/云真实执行，由 operator 在"
            "设备上后台跑，AGENTS.md §7）。本 CLI 用 --fake 验控制流；真实接线见模块 docstring。"
        )

    records = load_records(args.records)
    executable = load_executable_map(args.executable)
    if args.limit is not None:
        records = records[: max(0, args.limit)]

    summary = collect_records(
        records,
        executable,
        route=fake_route,
        execute=fake_execute,
        judge=fake_judge,
    )
    out = Path(args.out) if args.out else default_runs_path()
    written = write_run_records(summary.records, out, resume=not args.no_resume)

    print(f"输入记录       : {summary.total}")
    print(f"产出合法记录   : {summary.collected}")
    print(f"跳过(无法判定) : {summary.skipped_undetermined}")
    print(f"跳过(异常)     : {summary.errored}")
    print(f"本次写入       : {written} 行")
    print(f"输出           : {out}")
    print("注：--fake 产出为合成数据，仅验控制流；真实采数由 operator 注入 route/execute。")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(_main())
