"""M3-⑧ 端侧执行能力摸底：探测逻辑 + 报告模板（docs/M3-详细设计.md §5⑧、工单 M3-⑧）。

在**真实端侧设备**上确认「端侧能否执行代码/工具类任务」，为 M3-⑨ OOD 泛化评测的
「正确上云」口径铺路。核心结论口径：

- **能执行**：端侧模型产出可执行形态（patch / tool_calls / 答案），且执行验证
  （:func:`execution_agent.judge_execution`）跑出确定结论 ``correct ∈ {True, False}``；
  此时 ``correct`` 就是正常跨分布泛化的执行验证结果；
- **不能执行**：**不是待修障碍，而是客观能力边界**——端侧没有执行条件（缺 git /
  pytest / bfcl-eval），或模型产不出可执行形态（无合法 patch / 无结构化 tool_calls）。
  这类任务路由应判「上云」（对应 :func:`ood_eval.apply_correct_rule` 的「上云边界场景」）。

本模块只给「探测编排 + 判定 + 报告」的**纯逻辑**（全部可单测、无网络无真实模型）：
``produce``（端侧模型产出）与 ``judge``（执行验证）都可注入 fake；真实端侧模型与真执行
由操作者在设备上跑（见 ``probe_edge_execution.py``）。

样本探测状态（每条样本对每档模型一个结论）：

- ``executable``：能执行（执行验证判出 ``correct=True/False``）；
- ``not_executable``：不能执行（能力边界，理由在 ``reason``）；
- ``data_missing``：数据未就绪（materialize 执行数据缺失，无法判定，不是能力边界）；
- ``infer_failed``：端侧推理失败（端点不可达/超时，无法判定）；
- ``judge_failed``：执行验证异常（判定器抛错，无法判定）。

单档结论（:data:`VERDICT_*`）：``can_execute`` / ``cannot_execute`` / ``undetermined``
（无样本、或全部数据未就绪/推理失败/判定异常时无法下结论）。
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from execution_agent import ExecutionVerdict, SWEBENCH_PATCH_INSTRUCTION, judge_execution
from ood_eval import record_identity

# ---------------------------------------------------------------- 状态与结论常量

# 单条样本的探测状态。
STATUS_EXECUTABLE = "executable"        # 能执行（执行验证判出 correct 布尔值）
STATUS_NOT_EXECUTABLE = "not_executable"  # 不能执行（能力边界）
STATUS_DATA_MISSING = "data_missing"    # 数据未就绪（materialize 执行数据缺失）
STATUS_INFER_FAILED = "infer_failed"    # 端侧推理失败（端点不可达/超时）
STATUS_JUDGE_FAILED = "judge_failed"    # 执行验证异常

# 无法下结论的状态（不是「能/不能执行」的二元判定）。
UNDETERMINED_STATUSES: frozenset[str] = frozenset(
    {STATUS_DATA_MISSING, STATUS_INFER_FAILED, STATUS_JUDGE_FAILED}
)

# 单档结论。
VERDICT_CAN_EXECUTE = "can_execute"        # 能执行
VERDICT_CANNOT_EXECUTE = "cannot_execute"  # 不能执行（能力边界 → 上云）
VERDICT_UNDETERMINED = "undetermined"      # 无法判定

_STATUS_LABELS: Mapping[str, str] = {
    STATUS_EXECUTABLE: "能执行",
    STATUS_NOT_EXECUTABLE: "不能执行",
    STATUS_DATA_MISSING: "数据未就绪",
    STATUS_INFER_FAILED: "推理失败",
    STATUS_JUDGE_FAILED: "判定异常",
}

_VERDICT_LABELS: Mapping[str, str] = {
    VERDICT_CAN_EXECUTE: "能执行",
    VERDICT_CANNOT_EXECUTE: "不能执行",
    VERDICT_UNDETERMINED: "无法判定",
}

# 报告里反复出现的能力边界说明（M3-⑧ 核心口径：不能执行不是待修障碍，而是上云边界）。
_CAPABILITY_BOUNDARY_NOTE = (
    "「不能执行」不是待修障碍，而是客观能力边界：真实用户会提各种 query，端侧就是没有"
    "执行条件。路由应把这类任务判为「上云」（对应 ood_eval.apply_correct_rule 的"
    "「上云边界场景」：正确上云算正确路由，硬发端侧算客观失败）。"
)


# ---------------------------------------------------------------- 数据就绪判定

def _is_missing(value: Any) -> bool:
    """materialize 字段是否缺失（None / 空串 / 空列表均视为缺失）。"""
    return value is None or value == "" or value == []


def required_materialized_fields(benchmark: str) -> tuple[str, ...]:
    """执行验证所需的 materialize 字段（缺失则样本判「数据未就绪」，无法判定能力）。

    - ``swebench``：``base_commit``（无它无法 git clone/apply 真执行）；
    - ``bfcl``：``ground_truth`` + ``initial_config``（官方 checker 逐 key 访问）；
    - ``pinchbench``：``grade_score``（官方 grader 阈值对照）。
    """
    benchmark = str(benchmark).lower()
    if benchmark == "swebench":
        return ("base_commit",)
    if benchmark == "bfcl":
        return ("ground_truth", "initial_config")
    if benchmark == "pinchbench":
        return ("grade_score",)
    return ()


# ---------------------------------------------------------------- 端侧模型产出

@dataclass(frozen=True, slots=True)
class CandidateOutput:
    """端侧模型对一条样本的产出。``status != "ok"`` 表示推理失败（推理失败/超时）。"""

    status: str  # "ok" | "error"
    raw_output: str = ""
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    error: str = ""


class OutputProducer(Protocol):
    """可 mock 的「端侧模型产出」接口（探测只依赖此协议）。"""

    def produce(self, record: Mapping[str, Any], tier: str) -> CandidateOutput:
        """让 ``tier`` 档端侧模型对 ``record`` 产出候选输出（patch / tool_calls / 答案）。"""


class DefaultProducer:
    """默认产出器：把 router-visible ``messages`` 交给端侧 ``client`` 跑文本补全。

    - ``swebench`` 追加 :data:`execution_agent.SWEBENCH_PATCH_INSTRUCTION`（约束只出 diff）；
    - ``bfcl`` / ``pinchbench`` 原样喂入 messages；
    - ``clients`` / ``model_ids`` 以 ``tier``（weak/medium/strong）为键，绑定各档真实端侧
      端点与本地模型名（见 ``real_latency.LATENCY_DEVICES``）。
    - **局限（诚实说明）**：端侧 ``edge_env.LocalApiClient`` 暂不支持 ``tools`` 参数，
      无法请求结构化 ``tool_calls``；故 bfcl 走默认产出器会因「无结构化 tool_calls」判
      「不能执行」。需要结构化 tool_calls 时，operator 可注入自定义 ``OutputProducer``。
    """

    def __init__(
        self,
        clients: Mapping[str, Any],
        model_ids: Mapping[str, str],
    ) -> None:
        self._clients = clients
        self._model_ids = model_ids

    def produce(self, record: Mapping[str, Any], tier: str) -> CandidateOutput:
        benchmark = str(record.get("benchmark", "")).lower()
        messages = [dict(m) for m in (record.get("messages") or [])]
        if benchmark == "swebench":
            messages.append({"role": "user", "content": SWEBENCH_PATCH_INSTRUCTION})
        client = self._clients[tier]
        model_id = self._model_ids[tier]
        try:
            result = client.complete(model_id, messages)
        except Exception as exc:  # noqa: BLE001 - 端点异常统一记推理失败，不中断整批
            return CandidateOutput(status="error", error=f"端侧推理异常：{exc!r}")
        status = getattr(result, "status", "error")
        if status != "ok":
            return CandidateOutput(
                status="error", error=getattr(result, "error", "") or status
            )
        return CandidateOutput(
            status="ok",
            raw_output=getattr(result, "raw_output", "") or "",
            tool_calls=tuple(getattr(result, "tool_calls", ()) or ()),
        )


# ---------------------------------------------------------------- 探测编排

@dataclass(frozen=True, slots=True)
class SampleProbeResult:
    """一条样本对一档模型的探测结论。"""

    tier: str
    record_id: str
    benchmark: str
    status: str  # 见 STATUS_*
    correct: bool | None
    reason: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_undetermined(self) -> bool:
        """是否无法下「能/不能执行」结论（数据未就绪/推理失败/判定异常）。"""
        return self.status in UNDETERMINED_STATUSES


def _default_judge(
    benchmark: str,
    record: Mapping[str, Any],
    raw_output: str,
    tool_calls: Sequence[Mapping[str, Any]],
    *,
    work_dir: str | None,
) -> ExecutionVerdict:
    return judge_execution(
        benchmark,
        record=record,
        raw_output=raw_output,
        tool_calls=list(tool_calls),
        work_dir=work_dir,
    )


def run_probe(
    records: Sequence[Mapping[str, Any]],
    tiers: Sequence[str],
    produce: OutputProducer,
    judge: Callable[..., ExecutionVerdict] | None = None,
    *,
    work_dir: str | None = None,
) -> list[SampleProbeResult]:
    """对 ``tiers`` 各档模型跑一遍 ``records`` 代码/工具类样本，逐条判定「能/不能执行」。

    每条样本流程：数据就绪预检 → 端侧模型产出 → 执行验证判 ``correct`` → 归类为
    ``executable`` / ``not_executable`` / ``data_missing`` / ``infer_failed`` /
    ``judge_failed``。``judge`` 默认走 :func:`execution_agent.judge_execution`。
    """
    judge = judge or _default_judge
    results: list[SampleProbeResult] = []
    for tier in tiers:
        for index, record in enumerate(records):
            benchmark = str(record.get("benchmark", "")).lower()
            record_id = record_identity(record, index)

            # 1. 数据就绪预检：materialize 执行数据缺失时无法判定能力（区别于「不能执行」）。
            missing = [
                f for f in required_materialized_fields(benchmark) if _is_missing(record.get(f))
            ]
            if missing:
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_DATA_MISSING, None,
                        f"缺 materialized 执行数据：{', '.join(missing)}（需先 materialize）",
                        {"missing_fields": missing},
                    )
                )
                continue

            # 2. 端侧模型产出候选输出；推理失败（端点不可达/超时）无法判定能力。
            try:
                candidate = produce.produce(record, tier)
            except Exception as exc:  # noqa: BLE001 - 自义产出器异常统一记推理失败
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_INFER_FAILED, None,
                        f"端侧推理异常：{exc!r}",
                        {},
                    )
                )
                continue
            if candidate.status != "ok":
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_INFER_FAILED, None,
                        candidate.error or "端侧推理失败",
                        {},
                    )
                )
                continue

            # 3. 执行验证；能执行 → correct 布尔；不能执行 → correct=None（能力边界）。
            try:
                verdict = judge(
                    benchmark,
                    record=record,
                    raw_output=candidate.raw_output,
                    tool_calls=candidate.tool_calls,
                    work_dir=work_dir,
                )
            except Exception as exc:  # noqa: BLE001 - 判定器异常如实记 judge_failed，不伪装
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_JUDGE_FAILED, None,
                        f"执行验证异常：{exc!r}",
                        {},
                    )
                )
                continue

            if verdict.correct is not None:
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_EXECUTABLE, verdict.correct,
                        verdict.reason, dict(verdict.evidence),
                    )
                )
            else:
                results.append(
                    SampleProbeResult(
                        tier, record_id, benchmark, STATUS_NOT_EXECUTABLE, None,
                        verdict.reason, dict(verdict.evidence),
                    )
                )
    return results


# ---------------------------------------------------------------- 汇总

@dataclass(frozen=True, slots=True)
class TierProbeSummary:
    """单档模型对一批样本的摸底汇总。"""

    tier: str
    n_total: int
    n_executable: int
    n_not_executable: int
    n_data_missing: int
    n_infer_failed: int
    n_judge_failed: int
    n_correct: int
    n_incorrect: int

    @property
    def n_undetermined(self) -> int:
        """无法判定能力的样本数（数据未就绪 + 推理失败 + 判定异常）。"""
        return self.n_data_missing + self.n_infer_failed + self.n_judge_failed

    @property
    def verdict(self) -> str:
        """单档结论：能执行 / 不能执行 / 无法判定（见 :data:`VERDICT_*`）。"""
        if self.n_total == 0:
            return VERDICT_UNDETERMINED
        if self.n_executable > 0:
            return VERDICT_CAN_EXECUTE
        if self.n_not_executable > 0:
            return VERDICT_CANNOT_EXECUTE
        return VERDICT_UNDETERMINED


def summarize_tier(tier: str, results: Sequence[SampleProbeResult]) -> TierProbeSummary:
    """把一档模型的所有样本结果汇总成 :class:`TierProbeSummary`。"""
    tier_results = [r for r in results if r.tier == tier]
    counts = Counter(r.status for r in tier_results)
    return TierProbeSummary(
        tier=tier,
        n_total=len(tier_results),
        n_executable=counts.get(STATUS_EXECUTABLE, 0),
        n_not_executable=counts.get(STATUS_NOT_EXECUTABLE, 0),
        n_data_missing=counts.get(STATUS_DATA_MISSING, 0),
        n_infer_failed=counts.get(STATUS_INFER_FAILED, 0),
        n_judge_failed=counts.get(STATUS_JUDGE_FAILED, 0),
        n_correct=sum(1 for r in tier_results if r.correct is True),
        n_incorrect=sum(1 for r in tier_results if r.correct is False),
    )


def summarize_all(
    results: Sequence[SampleProbeResult],
    tiers: Sequence[str],
) -> dict[str, TierProbeSummary]:
    """全部档位的汇总：``{tier: TierProbeSummary}``。"""
    return {tier: summarize_tier(tier, results) for tier in tiers}


def edge_executable_by_record(
    results: Sequence[SampleProbeResult],
) -> dict[str, bool | None]:
    """把逐档样本结论折成「每条记录端侧整体能否执行」——直接喂 M3-⑨ OOD 的
    ``edge_executable`` 字段。

    - 任一端侧档位能执行 → ``True``；
    - 无档位能执行、但至少一档被真探到「不能执行」 → ``False``（上云边界场景）；
    - 全部档位都数据未就绪/推理失败 → ``None``（无法判定）。
    """
    by_record: dict[str, list[str]] = {}
    for r in results:
        by_record.setdefault(r.record_id, []).append(r.status)

    out: dict[str, bool | None] = {}
    for record_id, statuses in by_record.items():
        if STATUS_EXECUTABLE in statuses:
            out[record_id] = True
        elif STATUS_NOT_EXECUTABLE in statuses:
            out[record_id] = False
        else:
            out[record_id] = None
    return out


# ---------------------------------------------------------------- 报告模板

def _summary_to_dict(summary: TierProbeSummary) -> dict[str, Any]:
    return {
        "tier": summary.tier,
        "verdict": summary.verdict,
        "verdict_label": _VERDICT_LABELS[summary.verdict],
        "n_total": summary.n_total,
        "n_executable": summary.n_executable,
        "n_not_executable": summary.n_not_executable,
        "n_data_missing": summary.n_data_missing,
        "n_infer_failed": summary.n_infer_failed,
        "n_judge_failed": summary.n_judge_failed,
        "n_correct": summary.n_correct,
        "n_incorrect": summary.n_incorrect,
    }


def _sample_to_dict(sample: SampleProbeResult) -> dict[str, Any]:
    return {
        "tier": sample.tier,
        "record_id": sample.record_id,
        "benchmark": sample.benchmark,
        "status": sample.status,
        "status_label": _STATUS_LABELS[sample.status],
        "correct": sample.correct,
        "reason": sample.reason,
        "evidence": dict(sample.evidence),
    }


def build_report(
    summaries: Mapping[str, TierProbeSummary],
    results: Sequence[SampleProbeResult],
) -> dict[str, Any]:
    """结构化报告（机器可读 JSON）：逐档结论 + 逐样本证据 + OOD ``edge_executable`` 映射。"""
    return {
        "tier_summaries": {tier: _summary_to_dict(s) for tier, s in summaries.items()},
        "samples": [_sample_to_dict(r) for r in results],
        "edge_executable_by_record": edge_executable_by_record(results),
        "capability_boundary_note": _CAPABILITY_BOUNDARY_NOTE,
    }


def render_report(
    summaries: Mapping[str, TierProbeSummary],
    results: Sequence[SampleProbeResult],
) -> str:
    """人读报告（Markdown）：「每档模型：能执行 / 不能执行 + 证据」+ 能力边界说明。"""
    lines: list[str] = ["# M3-⑧ 端侧执行能力摸底报告", ""]

    lines.append("## 每档模型结论")
    lines.append("")
    lines.append(
        "| 档位 | 结论 | 能执行 | 判 correct | 判错误 | 不能执行 | 数据未就绪 | 推理失败 | 判定异常 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for tier in summaries:
        s = summaries[tier]
        lines.append(
            f"| {tier} | {_VERDICT_LABELS[s.verdict]} | {s.n_executable}/{s.n_total} "
            f"| {s.n_correct} | {s.n_incorrect} | {s.n_not_executable} "
            f"| {s.n_data_missing} | {s.n_infer_failed} | {s.n_judge_failed} |"
        )
    lines.append("")

    lines.append("## 证据（按档位 · 按样本）")
    lines.append("")
    for tier in summaries:
        tier_results = [r for r in results if r.tier == tier]
        lines.append(f"### {tier}")
        if not tier_results:
            lines.append("（无样本）")
        for r in tier_results:
            label = _STATUS_LABELS[r.status]
            if r.correct is True:
                outcome = "correct=True"
            elif r.correct is False:
                outcome = "correct=False"
            else:
                outcome = "correct=None"
            line = f"- `{r.record_id}` [{r.benchmark}]：{label}（{outcome}）"
            if r.reason:
                line += f" — {r.reason}"
            lines.append(line)
        lines.append("")

    lines.append("## 能力边界说明")
    lines.append("")
    lines.append(_CAPABILITY_BOUNDARY_NOTE)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- JSON 落盘

def write_report_json(path: str, report: Mapping[str, Any]) -> None:
    """把结构化报告写盘（UTF-8，ensure_ascii=False，可直接喂 M3-⑨）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
