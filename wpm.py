"""M2 WPM 进度判断 wpm.py（docs/M2-详细设计.md §2.1，工单 M2-②）。

M2 阶段没有每步 GT，本模块用 off-the-shelf 预训练模型（复用
:class:`scoring_pipeline.OpenAIApiClient`）读当前上下文，判断「这一步是否推进了
任务」，输出三态进度信号（``progressed / stalled / regressed``）作为中间步软标签，
供 M2-⑤ 在线更新消费。**不 train** 专门价值函数 / PRM，只利用预训练模型的「世界知识」。

- 输入：当前上下文 = 系统提示词 + 历史 + 当前输出；
- 输出：:class:`ProgressJudgment`（``signal`` 三态枚举 + 可选 ``confidence`` [0,1] + ``reason``）；
- 判断不了 → ``signal=None``（不猜），``reason`` 给出原因。

严格约定（AGENTS.md §4.6/§5）：

- 真实 API 调用、**严禁 mock**——单测只注入 fake client 验解析/三态/None 分支；
- key 走 :func:`config.load_secrets`，不回退环境变量、不打印密钥；
- 超时即失败 → 判不了（``signal=None``，超时即失败）；
- 结构化可解析：judge 输出 JSON，解析失败一律 ``signal=None``（不猜）。

用法：``python -m wpm --limit 1``（读 trajectories.jsonl，真实调 API 判 ≥1 条轨迹）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import config
from scoring_pipeline import ApiClient, OpenAIApiClient

# 环境变量：覆盖 progress.jsonl 的默认落盘路径（仓库外，不进 git）。
PROGRESS_ENV = "AGENTROUTER_PROGRESS_PATH"

# 默认 WPM judge 模型画像 id（strong 档，siliconflow 可达）；可用 --model 换 judge 画像。
DEFAULT_WPM_MODEL_ID = "model:deepseek-v4.1-flash:v1"

# WPM judge 超时（秒）：要读完整上下文再判，长输入需要更久（同 evaluator 的 judge）。
DEFAULT_WPM_TIMEOUT_S = 180.0


# ---------------------------------------------------------------- 三态信号

class ProgressSignal(str, Enum):
    """WPM 的一步「进度信号」三态（中间步软标签）。

    - ``PROGRESSED``：这一步推进了任务；
    - ``STALLED``：这一步停滞（重复/复述/没有新进展/无关/空）；
    - ``REGRESSED``：这一步倒退（推翻正确的先前工作/引入错误结论/朝错误方向）。
    """

    PROGRESSED = "progressed"
    STALLED = "stalled"
    REGRESSED = "regressed"


def parse_signal(value: Any) -> ProgressSignal | None:
    """把 judge 输出的字符串归一化成 :class:`ProgressSignal`；无法识别返回 ``None``。

    只认三种规范值（容忍首尾空白与大小写），其余一律 ``None``（不猜）。
    """
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    try:
        return ProgressSignal(key)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class ProgressJudgment:
    """WPM 对一步的判定结果。

    - ``signal``：三态进度信号；``None`` 表示**判不了**（API 失败 / 输出不可解析 /
      judge 显式放弃），此时不猜；
    - ``confidence``：judge 自报的置信度 [0,1]；缺失/非法为 ``None``；
    - ``reason``：judge 的一句话理由或判不了的原因。
    """

    signal: ProgressSignal | None
    confidence: float | None = None
    reason: str = ""


# ---------------------------------------------------------------- WPM 提示词

WPM_PROMPT = """\
You are judging whether a single step in a multi-step task advanced the task toward \
its goal. Read the task's system instructions, the conversation history so far, and \
the current step's output, then classify the effect of the CURRENT STEP ONLY:

- "progressed": the step moves the task meaningfully forward (new correct work, a \
correct sub-conclusion, or a correct action toward the goal);
- "stalled": the step does not move the task forward (repeats or restates prior \
content, adds nothing new, is irrelevant, or is empty);
- "regressed": the step makes the task worse (undoes correct prior work, introduces \
a wrong claim or action, or leads the task in a wrong direction).

Hard rules:
- Judge the current step, not the whole task.
- If the current output is empty, return signal "stalled", not "regressed".
- If you cannot determine the effect, return signal null. Never guess.

Return only a JSON object, no prose, no markdown fences, matching exactly:
{
  "signal": "progressed" | "stalled" | "regressed" | null,
  "confidence": 0.0,
  "reason": "one short sentence"
}
"""


def _parse_wpm_json(text: str) -> dict[str, Any] | None:
    """把 judge 输出解析成 JSON 对象；畸形/越界一律 ``None``（不猜）。"""
    content = (text or "").strip()
    # 容错：judge 可能包一层 ```json ... ``` 代码块。
    if content.startswith("```") and content.endswith("```"):
        content = content[3:-3].strip()
        if content.startswith("json"):
            content = content[4:].lstrip()
    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        if start < 0:
            return None
        try:
            obj, end = json.JSONDecoder().raw_decode(content[start:])
        except json.JSONDecodeError:
            return None
        # 只接受「正好落在一个 JSON 对象上」的输出，后面再有内容视为不可靠。
        if content[start + end:].strip():
            return None
        raw = obj
    return raw if isinstance(raw, dict) else None


def _parse_confidence(value: Any) -> float | None:
    """置信度只能是 [0,1] 的数字（bool 是 int 子类，显式排除）；否则 ``None``。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        confidence = float(value)
        if 0.0 <= confidence <= 1.0:
            return confidence
    return None


# ---------------------------------------------------------------- 上下文组装

def _message_text(message: Mapping[str, Any]) -> str:
    """把一条 OpenAI 风格消息拍平成纯文本（content 拍平，tool_calls 只记名称）。"""
    role = str(message.get("role") or "unknown")
    content = message.get("content")
    if isinstance(content, list):
        body = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, Mapping) and part.get("type") == "text"
        )
    elif content is None:
        body = ""
    else:
        body = str(content)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        names = [
            tc.get("function", {}).get("name", "")
            for tc in tool_calls
            if isinstance(tc, Mapping)
        ]
        names = [n for n in names if n]
        if names:
            suffix = "[tool calls: " + ", ".join(names) + "]"
            body = f"{body}\n{suffix}" if body else suffix
    return f"[{role}]\n{body}"


def build_wpm_user_message(
    system: str,
    history: Sequence[Mapping[str, Any]],
    current_output: str,
) -> str:
    """把 WPM 的输入（系统提示词 + 历史 + 当前输出）组装成 judge 的 user 消息。"""
    parts: list[str] = []
    if system:
        parts.append("TASK SYSTEM INSTRUCTIONS:\n" + system)
    if history:
        parts.append("CONVERSATION HISTORY SO FAR:\n" + "\n".join(_message_text(m) for m in history))
    parts.append("CURRENT STEP OUTPUT:\n" + (current_output or "(empty)"))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- 判定

def judge_step(
    client: ApiClient,
    model_id: str,
    *,
    system: str = "",
    history: Sequence[Mapping[str, Any]] = (),
    current_output: str,
) -> ProgressJudgment:
    """对一步判进度：调 off-the-shelf 模型读「系统提示词 + 历史 + 当前输出」。

    返回 :class:`ProgressJudgment`；判不了时 ``signal=None``（不猜）：
    - API 调用失败/超时（``status != "ok"``）→ ``signal=None``；
    - judge 输出解析不出合法 JSON → ``signal=None``；
    - JSON 里 ``signal`` 缺失 / 为 null / 非法 → ``signal=None``。
    """
    payload = build_wpm_user_message(system=system, history=history, current_output=current_output)
    result = client.complete(
        model_id,
        [
            {"role": "system", "content": WPM_PROMPT},
            {"role": "user", "content": payload},
        ],
    )
    if getattr(result, "status", "error") != "ok":
        return ProgressJudgment(
            signal=None,
            reason="WPM judge 调用失败："
            + (getattr(result, "error", "") or getattr(result, "status", "") or "unknown"),
        )
    raw = _parse_wpm_json(getattr(result, "raw_output", "") or "")
    if raw is None:
        return ProgressJudgment(signal=None, reason="WPM judge 未返回合法 JSON 对象（拒绝猜测）")
    signal = parse_signal(raw.get("signal"))
    if signal is None:
        return ProgressJudgment(
            signal=None,
            reason=f"WPM judge 未给出三态 signal（值为 {raw.get('signal')!r}），判不了不猜",
        )
    return ProgressJudgment(
        signal=signal,
        confidence=_parse_confidence(raw.get("confidence")),
        reason=str(raw.get("reason", "")),
    )


def judge_trajectory(client: ApiClient, model_id: str, trajectory: Any) -> ProgressJudgment:
    """对一条 :class:`trajectory_store.Trajectory` 判进度。

    轨迹的 ``context``（系统提示词 + 任务/历史组装文本）作为任务上下文，
    ``output``（模型本步输出）作为「当前输出」。``trajectory`` 只要求带
    ``context`` / ``output`` 属性，不在模块顶层 import trajectory_store（避免把
    torch 拽进 wpm 的单测）。
    """
    return judge_step(
        client,
        model_id,
        system="",
        history=[{"role": "user", "content": getattr(trajectory, "context", "") or ""}],
        current_output=getattr(trajectory, "output", "") or "",
    )


# ---------------------------------------------------------------- progress.jsonl 读写

def default_progress_path() -> Path:
    """progress.jsonl 默认路径：``AGENTROUTER_PROGRESS_PATH`` 或 ``~/.cache/agentrouter/progress.jsonl``。"""
    override = os.environ.get(PROGRESS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "progress.jsonl"


def _progress_key(query_id: str, model_id: str) -> tuple[str, str]:
    return (query_id, model_id)


def judgment_to_dict(query_id: str, model_id: str, judgment: ProgressJudgment) -> dict[str, Any]:
    """构造 progress.jsonl 的一行（signal 为 None 时写 JSON null）。"""
    return {
        "query_id": query_id,
        "model_id": model_id,
        "signal": judgment.signal.value if judgment.signal else None,
        "confidence": judgment.confidence,
        "reason": judgment.reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def iter_progress_records(progress_path: Path | str) -> list[dict[str, Any]]:
    """按文件顺序读取 progress.jsonl 全部记录（缺失文件视为空）。"""
    path = Path(progress_path)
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


def load_progress_map(progress_path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(query_id, model_id): 最后一次进度记录}``，用于断点续判与去重。"""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for record in iter_progress_records(progress_path):
        latest[_progress_key(record["query_id"], record["model_id"])] = record
    return latest


# ---------------------------------------------------------------- 批量判定

@dataclass(frozen=True, slots=True)
class ProgressSummary:
    """一次 judge_trajectories 的统计结果。"""

    progress_path: str
    trajectories: int
    judged: int
    skipped: int
    progressed: int
    stalled: int
    regressed: int
    unjudgeable: int


def judge_trajectories(
    trajectories: Iterable[Any],
    client: ApiClient,
    *,
    model_id: str = DEFAULT_WPM_MODEL_ID,
    progress_path: Path | str,
    resume: bool = True,
    limit: int | None = None,
    delay: float = 0.0,
) -> ProgressSummary:
    """对多条轨迹判进度并增量落盘 progress.jsonl。

    - ``resume``：跳过 progress.jsonl 里已判过的 ``(query_id, model_id)``（不重复付费）；
    - ``limit``：只处理前 N 条；
    - 每条结果的 ``signal`` 三态统计；``signal=None``（判不了）单独计数。

    边判边追加，中途崩溃不丢已完成的判定。
    """
    path = Path(progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple[str, str], dict[str, Any]] = load_progress_map(path) if resume else {}

    traj_list = list(trajectories)
    if limit is not None:
        traj_list = traj_list[:limit]

    judged = 0
    skipped = 0
    with path.open("a", encoding="utf-8") as f:
        for trajectory in traj_list:
            query_id = str(getattr(trajectory, "query_id", "") or "")
            if not query_id:
                continue
            key = _progress_key(query_id, model_id)
            if key in done:
                skipped += 1
                continue
            judgment = judge_trajectory(client, model_id, trajectory)
            line = judgment_to_dict(query_id, model_id, judgment)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            done[key] = line
            judged += 1
            if delay > 0:
                time.sleep(delay)

    final = load_progress_map(path)
    progressed = sum(1 for r in final.values() if r.get("signal") == ProgressSignal.PROGRESSED.value)
    stalled = sum(1 for r in final.values() if r.get("signal") == ProgressSignal.STALLED.value)
    regressed = sum(1 for r in final.values() if r.get("signal") == ProgressSignal.REGRESSED.value)
    unjudgeable = sum(1 for r in final.values() if r.get("signal") is None)
    return ProgressSummary(
        progress_path=str(path),
        trajectories=len(traj_list),
        judged=judged,
        skipped=skipped,
        progressed=progressed,
        stalled=stalled,
        regressed=regressed,
        unjudgeable=unjudgeable,
    )


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m wpm",
        description="M2 WPM 进度判断：读 trajectories.jsonl，真实调 off-the-shelf 模型判每步进度。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只判前 N 条轨迹（真实 API 一次/条；先用小 N 验证）。",
    )
    parser.add_argument(
        "--trajectories-path",
        default=None,
        help=f"轨迹 JSONL 路径（默认走 trajectory_store，~/.cache/agentrouter/trajectories.jsonl）。",
    )
    parser.add_argument(
        "--progress-path",
        default=None,
        help=f"progress.jsonl 落盘路径（默认 {default_progress_path()}）。",
    )
    parser.add_argument("--model", default=DEFAULT_WPM_MODEL_ID, help="WPM judge 模型画像 id。")
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_WPM_TIMEOUT_S,
        help=f"单次 judge 超时秒数（默认 {DEFAULT_WPM_TIMEOUT_S}；超时判判不了）。",
    )
    parser.add_argument("--no-resume", action="store_true", help="无视已判过的轨迹，全量重判。")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="每次 judge 调用后的间隔秒数（默认 0；撞限流时设 3~5）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要读轨迹（trajectory_store → routing_eval → torch）。
    from trajectory_store import TrajectoryStore, default_trajectory_path

    trajectories_path = Path(args.trajectories_path) if args.trajectories_path else default_trajectory_path()
    progress_path = Path(args.progress_path) if args.progress_path else default_progress_path()

    store = TrajectoryStore(trajectories_path)
    trajectories = store.load()
    client = OpenAIApiClient(config.load_secrets(), timeout=args.timeout)

    summary = judge_trajectories(
        trajectories,
        client,
        model_id=args.model,
        progress_path=progress_path,
        resume=not args.no_resume,
        limit=args.limit,
        delay=args.delay,
    )

    print(f"trajectories_path : {trajectories_path}")
    print(f"progress_path     : {summary.progress_path}")
    print(f"候选轨迹数        : {summary.trajectories}")
    print(f"本次新判定        : {summary.judged}")
    print(f"跳过（已判过）    : {summary.skipped}")
    print(f"progressed        : {summary.progressed}")
    print(f"stalled           : {summary.stalled}")
    print(f"regressed         : {summary.regressed}")
    print(f"判不了(signal=null): {summary.unjudgeable}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())