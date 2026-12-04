"""答案表判对错（docs/M1-详细设计.md §30、§10 工单④b）。

用 scoring_pipeline（④a）落盘的 ``raw_output`` 判 ``correct``，回填
``answer_table[prefix][model].correct``。

各 workload 对接的「官方」evaluator（均来自 TwinRouterBench 官方生成/评测链路，
``CommonstackAI/TwinRouterBench`` 的 ``twinrouterbench/data_generation/`` 与
``docs/DATA_GENERATION.md``）：

=============================  ============================================  ==================
workload                      官方 evaluator                                 本模块是否可本地跑
=============================  ============================================  ==================
SWE-bench Verified             官方 Docker 执行验证（mini-swe-agent 2.2.8 +    否（需 Docker + 完整轨迹）
                              swebench 3.0.15 ``run_upstream_eval``）
BFCL                          bfcl-eval 官方状态/响应/无关性 check            否（需 bfcl-eval + 结构化 tool_calls + 执行）
PinchBench                    官方 OpenClaw skill runner + grader            否（需 node + OpenClaw + skill 目录）
mtRAG                         官方 open-ended answer judge（LLM 判 faithfulness/   是（LLM judge）
                              appropriateness/completeness）
QMSum                         官方 open-ended answer judge（同上）           是（LLM judge）
=============================  ============================================  ==================

本模块**不直接实现执行环境**（不写 Docker / 不跑 OpenClaw）——那三类 workload 的判分
转交 :mod:`execution_agent` 用本机 Python 复刻官方判分逻辑（真执行）。当 materialized
源数据 / 结构化输出（patch / tool_calls）就绪时得 bool；缺前置条件时统一回落到
``correct=None``，并在 ``reason`` / ``evidence`` 里给出官方最小可运行路径与本地未执行原因，
供后续有执行环境时接入。

mtRAG / QMSum 复用 TwinRouterBench 官方 judge：把 ``open_ended_judge_v1`` 提示词 +
``judge_open_ended`` 协议原样搬来，用真实 judge 模型 API 判对错。question_bank 的
记录只带 router-visible prefix（messages），**不含黄金参考答案**，所以 judge 的
``reference`` 字段置 ``None``，判的是「答案对 prefix 里的证据（passages / transcript）
是否 faithful / appropriate / complete」——这正是官方 judge 的核心，也是这两类任务
判 correct 的可运行口径。

超时/出错（``status != "ok"``）按约定回填 ``correct=False``（超时即失败，
AGENTS.md §4.6）。

用法：``python -m evaluator --limit 100``（judge 已有 raw_output 的记录并回填）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import config
from answer_table import AnswerEntry, AnswerTable
from scoring_pipeline import (
    OpenAIApiClient,
    build_answer_table,
    default_runs_path,
    load_run_map,
    normalize_messages,
)

import execution_agent

# 判错结果落盘路径（默认 ~/.cache/agentrouter/verdicts.jsonl，可被环境变量覆盖）。
VERDICTS_ENV = "AGENTROUTER_VERDICTS_PATH"

# 默认 judge 模型画像 id（strong 档）。
DEFAULT_JUDGE_MODEL_ID = "model:deepseek-v4-pro:v1"

# judge 模型超时（秒）：judge 要处理完整 prefix（mtRAG/QMSum 单条 10~30KB，
# 且官方协议会把 task_messages + conversation_prefixes 各发一遍），
# 45s 会大量超时；实测 strong 端点在长输入上需 60~120s（AGENTS.md §4.6 允许长调用更长超时）。
DEFAULT_JUDGE_TIMEOUT_S = 180.0


# ---------------------------------------------------------------- 官方 judge 提示词
# 一字不差取自 TwinRouterBench 的 twinrouterbench/data_generation/prompts/open_ended_judge_v1.txt。
OPEN_ENDED_JUDGE_PROMPT = """\
Judge the current answer against the supplied task, reference evidence, and
conversation prefix. First decide whether the current turn is actually solved,
then assess Faithfulness, Appropriateness, and Completeness independently.

Hard rules:
- Any conflict with supplied evidence is a failure.
- Unsupported factual additions are a failure.
- Missing a required part of the request is a failure.
- Uncertainty in the verdict is a failure.

Return JSON matching:
{
  "passed": true,
  "faithfulness": true,
  "appropriateness": true,
  "completeness": true,
  "evidence_conflict": false,
  "uncertain": false,
  "reason": "..."
}
"""


# ---------------------------------------------------------------- 判定结果

@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """单个 ``(prefix, model)`` 跑分记录的判定结果。

    - ``correct`` 为布尔值：真实判定（True/False）；
    - ``correct`` 为 ``None``：本环境**判不了**（执行型 workload 缺执行环境，
      或 judge 调用/解析失败），此时 ``reason`` 给出原因，``evidence["minimal_path"]``
      给最小可运行路径。
    """

    correct: bool | None
    method: str
    reason: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)


# ---- 三类「执行环境」workload 的官方最小可运行路径（本模块不自己实现执行环境）

EXECUTION_PATHS: dict[str, dict[str, Any]] = {
    "swebench": {
        "official": "SWE-bench 官方 Docker 执行验证（mini-swe-agent==2.2.8 + swebench==3.0.15 run_upstream_eval）",
        "method": "swebench_execution",
        "why_not_local": "raw_output 是单步 agent 动作（shell 命令/推理），不是可打的完整 git patch；"
                         "官方验证要重建整条 agent 轨迹并在 Docker 容器里跑 FAIL_TO_PASS/PASS_TO_PASS 测试。",
        "minimal_path": (
            "pip install -e '.[generation-swe]'（需 Docker），materialize SWE-bench instance 记录，"
            "用 mini-swe-agent 2.2.8 跑完多步轨迹得到 submission patch，再走 swebench 3.0.15 "
            "run_upstream_eval(resolved=FAIL_TO_PASS 全过)。"
        ),
    },
    "bfcl": {
        "official": "bfcl-eval 官方状态/响应/无关性 check（multi_turn_checker + multi_turn_irrelevance_checker）",
        "method": "bfcl_official_check",
        "why_not_local": "官方 check 需要结构化的 function call 并做有状态工具执行；"
                        "scoring_pipeline 落的 raw_output 是自然语言 plan（且没传 tools），不是可执行的函数调用。",
        "minimal_path": (
            "pip install bfcl-eval；用 bfcl_eval.utils.load_dataset_entry / load_ground_truth_entry "
            "materialize entry+ground_truth，对结构化 tool_calls 执行 execute_multi_turn_func_call 后再跑 "
            "multi_turn_checker / multi_turn_irrelevance_checker。"
        ),
    },
    "pinchbench": {
        "official": "PinchBench 官方 OpenClaw skill runner + grader（lib_grading.grade_task）",
        "method": "pinchbench_grader",
        "why_not_local": "官方 grader 需要 node + OpenClaw 真实执行任务 skill 并拿 execution_result 打分；"
                        "raw_output 是单步文本，无法离线复现。",
        "minimal_path": (
            "需 node + OpenClaw + materialized skill 目录；跑 lib_agent.execute_openclaw_task 得到 "
            "execution_result，再 lib_grading.grade_task(judge_model=…) 打分；阈值 automated 0.85 / "
            "llm_judge 0.65 / hybrid 0.75。"
        ),
    },
}

# 两类可本地判的 workload（官方 open-ended LLM judge）。
_OPEN_ENDED_WORKLOADS = ("mtrag", "qmsum")


# ---------------------------------------------------------------- judge 模型解析

def _parse_judge_json(text: str) -> dict[str, Any] | None:
    """把 judge 模型的输出解析成 JSON 对象；越界/畸形一律返回 ``None``（不猜）。"""
    content = (text or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content[3:-3].strip()
        if content.startswith("json"):
            content = content[4:].lstrip()
    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        if start <= 0:
            return None
        try:
            obj, end = json.JSONDecoder().raw_decode(content[start:])
        except json.JSONDecodeError:
            return None
        if content[start + end:].strip():
            return None
        raw = obj
    return raw if isinstance(raw, dict) else None


def judge_open_ended(
    record: Mapping[str, Any],
    raw_output: str,
    *,
    client: Any,
    judge_model_id: str,
    reference: Any = None,
) -> JudgeVerdict:
    """官方 open-ended judge（mtRAG / QMSum 共用）。

    沿用 TwinRouterBench ``judge_open_ended`` 的协议与提示词：把 task messages +
    候选答案 + （可选的）reference 交给 judge 模型，回收结构化 JSON 裁决。
    ``passed`` 为 bool 时 ``correct = passed``；否则判不了。
    """
    benchmark = str(record.get("benchmark"))
    method = f"{benchmark}_open_ended_judge"
    task_messages = normalize_messages(record.get("messages") or [])
    payload = {
        "task_messages": task_messages,
        "candidate_responses": [{"role": "assistant", "content": raw_output or ""}],
        "reference": reference,
        "conversation_prefixes": [task_messages],
    }
    result = client.complete(
        judge_model_id,
        [
            {"role": "system", "content": OPEN_ENDED_JUDGE_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    )
    if getattr(result, "status", "error") != "ok":
        return JudgeVerdict(
            correct=None,
            method=method,
            reason=f"judge 模型调用失败：{getattr(result, 'error', '') or getattr(result, 'status', '')}",
        )
    raw = _parse_judge_json(getattr(result, "raw_output", "") or "")
    if raw is None:
        return JudgeVerdict(
            correct=None,
            method=method,
            reason="judge 模型未返回合法 JSON 对象（拒绝猜测裁决）",
        )
    passed = raw.get("passed")
    if type(passed) is not bool:
        return JudgeVerdict(
            correct=None,
            method=method,
            reason=f"judge 缺 passed 布尔字段：{raw.get('passed')!r}",
        )
    evidence = {
        "faithfulness": raw.get("faithfulness"),
        "appropriateness": raw.get("appropriateness"),
        "completeness": raw.get("completeness"),
        "evidence_conflict": raw.get("evidence_conflict"),
        "uncertain": raw.get("uncertain"),
    }
    return JudgeVerdict(
        correct=passed,
        method=method,
        reason=str(raw.get("reason", "")),
        evidence=evidence,
    )


def judge_record(
    record: Mapping[str, Any],
    raw_output: str,
    *,
    client: Any | None = None,
    judge_model_id: str = DEFAULT_JUDGE_MODEL_ID,
    tool_calls: Sequence[Mapping[str, Any]] = (),
) -> JudgeVerdict:
    """按 workload 分派官方 evaluator；执行型 workload 先试本地真执行（execution_agent）。

    执行型 workload：有 materialized 源数据 + 结构化输出（patch / tool_calls）时走
    本地真执行得出 bool；缺前置条件时回落到官方最小可运行路径（``correct=None``）。
    """
    benchmark = str(record.get("benchmark"))
    if benchmark in _OPEN_ENDED_WORKLOADS:
        if client is None:
            raise ValueError(f"{benchmark} 的 open-ended judge 需要真实 client")
        return judge_open_ended(
            record, raw_output, client=client, judge_model_id=judge_model_id
        )
    spec = EXECUTION_PATHS.get(benchmark)
    if spec is None:
        return JudgeVerdict(
            correct=None,
            method=f"{benchmark}_unknown",
            reason=f"未知 workload：{benchmark!r}",
        )

    # 先试本地真执行（execution_agent 复刻官方判分逻辑，无 Docker/OpenClaw）。
    local = execution_agent.judge_execution(
        benchmark, record=record, raw_output=raw_output, tool_calls=tool_calls
    )
    if local.correct is not None:
        return JudgeVerdict(
            correct=local.correct,
            method=local.method,
            reason=local.reason,
            evidence=dict(local.evidence),
        )
    # 跑不动：保留官方最小路径，附上本地未执行的原因（不冒充判出来了）。
    return JudgeVerdict(
        correct=None,
        method=spec["method"],
        reason=spec["why_not_local"],
        evidence={
            "official": spec["official"],
            "minimal_path": spec["minimal_path"],
            "local_attempt": local.reason,
        },
    )


# ---------------------------------------------------------------- verdicts.jsonl 读写

def default_verdicts_path() -> Path:
    """verdicts.jsonl 默认路径：``AGENTROUTER_VERDICTS_PATH`` 或 ``~/.cache/agentrouter/verdicts.jsonl``。"""
    override = os.environ.get(VERDICTS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "verdicts.jsonl"


def _verdict_key(prefix_id: str, model_id: str) -> tuple[str, str]:
    return (prefix_id, model_id)


def _verdict_line(
    prefix_id: str,
    model_id: str,
    benchmark: str,
    verdict: JudgeVerdict,
) -> dict[str, Any]:
    return {
        "prefix_id": prefix_id,
        "model_id": model_id,
        "benchmark": benchmark,
        "method": verdict.method,
        "correct": verdict.correct,
        "reason": verdict.reason,
        "evidence": dict(verdict.evidence),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def iter_verdict_records(verdicts_path: Path | str) -> list[dict[str, Any]]:
    """按文件顺序读取 verdicts.jsonl 全部记录（缺失文件视为空）。"""
    path = Path(verdicts_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_verdict_map(verdicts_path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(prefix_id, model_id): 最后一次判定记录}``，用于断点续判。"""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for record in iter_verdict_records(verdicts_path):
        latest[_verdict_key(record["prefix_id"], record["model_id"])] = record
    return latest


def answer_table_with_correct(
    runs: Iterable[Mapping[str, Any]],
    verdicts: Iterable[Mapping[str, Any]],
) -> AnswerTable:
    """从 run 记录 + 判定记录填 ``answer_table``（tokens/latency 来自 runs，correct 来自 verdicts）。

    无 verdict 的条目 ``correct`` 保持 ``None``（尚未判定）。
    """
    table: AnswerTable = build_answer_table(runs)
    for v in verdicts:
        prefix_id = v["prefix_id"]
        model_id = v["model_id"]
        entry = table.get(prefix_id, {}).get(model_id)
        if entry is None:
            continue
        table[prefix_id][model_id] = AnswerEntry(
            correct=v.get("correct"),
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            latency_ms=entry.latency_ms,
        )
    return table


# ---------------------------------------------------------------- 回填管道

@dataclass(frozen=True, slots=True)
class EvaluateSummary:
    """一次 evaluate_runs 的统计结果。"""

    verdicts_path: str
    runs: int
    new_verdicts: int
    skipped: int
    correct_true: int
    correct_false: int
    unjudgeable: int


def evaluate_runs(
    records: Mapping[str, Mapping[str, Any]],
    runs: Iterable[Mapping[str, Any]],
    *,
    client: Any,
    judge_model_id: str = DEFAULT_JUDGE_MODEL_ID,
    verdicts_path: Path | str,
    resume: bool = True,
    delay: float = 0.0,
) -> EvaluateSummary:
    """对 run 记录判定 correct 并增量落盘 verdicts.jsonl。

    - ``status != "ok"``（超时/出错）→ ``correct=False``（超时即失败）；
    - ``status == "ok"`` → 按 workload 分派：mtRAG/QMSum 用 LLM judge 真判；
      SWE-bench/BFCL/PinchBench 判不了 → ``correct=None`` + 最小路径；
    - ``resume``：跳过 verdicts.jsonl 已存在的 ``(prefix_id, model_id)``。

    返回统计；边判边追加，中途崩溃不丢已完成的判定。
    """
    path = Path(verdicts_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple[str, str], dict[str, Any]] = load_verdict_map(path) if resume else {}

    new_verdicts = 0
    skipped = 0
    total_runs = 0
    with path.open("a", encoding="utf-8") as f:
        for run in runs:
            total_runs += 1
            prefix_id = str(run.get("prefix_id", ""))
            model_id = str(run.get("model_id", ""))
            if not prefix_id or not model_id:
                continue
            key = _verdict_key(prefix_id, model_id)
            if key in done:
                skipped += 1
                continue

            status = run.get("status")
            benchmark = str(records.get(prefix_id, {}).get("benchmark", ""))
            if status != "ok":
                verdict = JudgeVerdict(
                    correct=False,
                    method=f"{benchmark or 'run'}_failed_run",
                    reason=f"跑分状态非 ok（{status!r}）：超时即失败",
                )
            else:
                record = records.get(prefix_id)
                if record is None:
                    verdict = JudgeVerdict(
                        correct=None,
                        method="missing_record",
                        reason=f"question_bank 里找不到 prefix_id {prefix_id!r}",
                    )
                else:
                    verdict = judge_record(
                        record,
                        run.get("raw_output") or "",
                        client=client,
                        judge_model_id=judge_model_id,
                        tool_calls=run.get("tool_calls") or (),
                    )

            line = _verdict_line(prefix_id, model_id, benchmark, verdict)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            done[key] = line
            new_verdicts += 1
            if delay > 0:
                time.sleep(delay)

    final = load_verdict_map(path)
    stats = {"true": 0, "false": 0, "none": 0}
    for record in final.values():
        correct = record.get("correct")
        key = "true" if correct is True else ("false" if correct is False else "none")
        stats[key] += 1
    return EvaluateSummary(
        verdicts_path=str(path),
        runs=total_runs,
        new_verdicts=new_verdicts,
        skipped=skipped,
        correct_true=stats["true"],
        correct_false=stats["false"],
        unjudgeable=stats["none"],
    )


# ---------------------------------------------------------------- 数据键

def _record_id(record: Mapping[str, Any], index: int) -> str:
    for key in ("id", "prefix_id"):
        value = record.get(key)
        if value:
            return str(value)
    return f"row_{index}"


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluator",
        description="答案表判对错：用官方 evaluator 判 raw_output 的正确性并回填 answer_table。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只判前 N 条已有 raw_output 的 run 记录。",
    )
    parser.add_argument("--runs-path", default=None, help="runs.jsonl 路径（默认走 scoring_pipeline）。")
    parser.add_argument("--verdicts-path", default=None, help="verdicts.jsonl 路径。")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL_ID, help="judge 模型画像 id。")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_JUDGE_TIMEOUT_S,
        help=f"judge 单次调用超时秒数（默认 {DEFAULT_JUDGE_TIMEOUT_S}；长输入需要更长，超时判判不了）。",
    )
    parser.add_argument("--no-resume", action="store_true", help="无视已有 verdicts.jsonl，全量重判。")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="每次 judge 调用后的间隔秒数（默认 0；避免 RPM 限流时设 3~5）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    from twinrouterbench.loader import load_question_bank

    records_list = load_question_bank()
    records = {_record_id(r, i): r for i, r in enumerate(records_list)}
    runs_path = Path(args.runs_path) if args.runs_path else default_runs_path()
    verdicts_path = Path(args.verdicts_path) if args.verdicts_path else default_verdicts_path()

    runs = load_run_map(runs_path).values()
    if args.limit is not None:
        runs = list(runs)[: args.limit]

    client = OpenAIApiClient(config.load_secrets(), timeout=args.timeout)
    summary = evaluate_runs(
        records,
        runs,
        client=client,
        judge_model_id=args.judge_model,
        verdicts_path=verdicts_path,
        resume=not args.no_resume,
        delay=args.delay,
    )

    table = answer_table_with_correct(
        load_run_map(runs_path).values(),
        iter_verdict_records(verdicts_path),
    )
    print(f"verdicts_path : {summary.verdicts_path}")
    print(f"run 记录数    : {summary.runs}")
    print(f"本次新判定    : {summary.new_verdicts}")
    print(f"跳过（已判过）: {summary.skipped}")
    print(f"correct=True  : {summary.correct_true}")
    print(f"correct=False : {summary.correct_false}")
    print(f"尚未判定/判不了: {summary.unjudgeable}")
    print(f"answer_table 条目: {sum(len(m) for m in table.values())}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())