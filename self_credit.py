"""M2 Self-Credit 自标注 credit self_credit.py（docs/M2-详细设计.md §2.2，工单 M2-③）。

M2 阶段没有每步 GT，本模块用 off-the-shelf 预训练模型（复用
:class:`scoring_pipeline.OpenAIApiClient`）对一条多步 rollout **自生成 summary + citation**：
summary 总结最终结果，citation 指向关键 turn——模型自己标注「哪些步骤对最终结果贡献大」，
再对每步 credit 做**组内重缩放**（同一条轨迹内归一化到和为 1）。与 WPM 互补：
WPM 判「这步推不推进」（M2-②），Self-Credit 判「这步重不重要」（本工单）。

- 输入：一条轨迹 = 任务上下文 + 每步输出（多步 rollout；单步轨迹退化为一步）；
- 输出：:class:`SelfCredit`（``summary`` + ``citations`` 关键 turn 索引 + 组内归一化的
  ``credits`` + ``key_steps``），供 M2-⑤ 在线更新消费；
- 判不了 → 返回 ``None``（不猜）。

严格约定（AGENTS.md §4.6/§5）：

- 真实 API 调用、**严禁 mock**——单测只注入 fake client 验解析/组内缩放/None 分支；
- key 走 :func:`config.load_secrets`，不回退环境变量、不打印密钥；
- 超时即失败 → 判不了（返回 ``None``）；
- 结构化可解析：judge 输出 JSON，解析失败一律 ``None``（不猜）。

用法：``python -m self_credit --limit 1``（读 trajectories.jsonl，真实调 API 标 ≥1 条轨迹）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import config
from scoring_pipeline import ApiClient, OpenAIApiClient

# 环境变量：覆盖 credit.jsonl 的默认落盘路径（仓库外，不进 git）。
CREDIT_ENV = "AGENTROUTER_CREDIT_PATH"

# 默认 Self-Credit 标注模型画像 id（judge 画像，独立强模型）；可用 --model 换。
DEFAULT_SELF_CREDIT_MODEL_ID = "model:deepseek-v4-pro:v1"

# Self-Credit 标注超时（秒）：要读完整 rollout 再总结 + 引关键 turn，长输入需要更久。
DEFAULT_SELF_CREDIT_TIMEOUT_S = 180.0


# ---------------------------------------------------------------- 标注结果

@dataclass(frozen=True, slots=True)
class SelfCredit:
    """Self-Credit 对一条轨迹（多步 rollout）的标注结果。

    - ``summary``：最终结果总结（judge 自生成）；
    - ``citations``：关键 turn 的 **1-based** 索引（citation 指向的 turn 记为关键步）；
    - ``credits``：每步 credit（重要性分数），**组内归一化**后和为 1.0；
    - ``key_steps``：每步是否关键（由 ``citations`` 推导，与 ``credits`` 同长）。
    """

    summary: str
    citations: tuple[int, ...]
    credits: tuple[float, ...]
    key_steps: tuple[bool, ...]


# ---------------------------------------------------------------- Self-Credit 提示词

SELF_CREDIT_PROMPT = """\
You are annotating credit for a multi-step agent rollout. The rollout consists of a task \
context (the request/goal) followed by numbered steps (each step is the assistant's output \
at that turn). Read the full rollout, then produce a credit assignment:

1. "summary": a concise summary of the FINAL result the rollout achieved (the outcome, \
not a step-by-step recap).
2. "citations": the 1-based turn indices of the KEY steps — the steps that most \
contributed to the final result. Only cite steps whose content actually drove or survived \
into the final result. If no step is clearly key, use an empty list.
3. "credits": an array of non-negative importance scores, one per step, with length equal \
to the number of steps. A step with no contribution is 0.0.

Hard rules:
- Turn indices are 1-based and refer to the order steps appear below (step 1, 2, ...).
- "credits" must have exactly one number per step; negative values are not allowed.
- Citations and credits must be consistent: cited (key) steps carry the large credit.
- If you cannot determine the credit assignment, return "credits": null and "citations": [].
- Never guess.

Return only a JSON object, no prose, no markdown fences, matching exactly:
{
  "summary": "one or two sentences",
  "citations": [1, 3],
  "credits": [0.4, 0.0, 0.6]
}
"""


# ---------------------------------------------------------------- JSON 解析

def _parse_json_object(text: str | None) -> dict[str, Any] | None:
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


def _parse_summary(value: Any) -> str:
    """summary 只能是字符串；缺失/非字符串一律空串（summary 是附带产物，不参与判不判得了）。"""
    return value if isinstance(value, str) else ""


def parse_citations(value: Any, n_steps: int) -> tuple[int, ...]:
    """把 judge 输出的 ``citations`` 归一化成 1-based 关键 turn 索引（排序去重，越界/非法丢弃）。

    只接受整数（或整数值的 float）列表 / 单个整数；其余形式一律空（不猜）。
    """
    if n_steps <= 0:
        return ()
    if isinstance(value, bool):
        return ()
    if isinstance(value, (int, float)) and float(value).is_integer():
        values: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return ()
    indices: set[int] = set()
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, int) or (isinstance(v, float) and float(v).is_integer()):
            idx = int(v)
            if 1 <= idx <= n_steps:
                indices.add(idx)
    return tuple(sorted(indices))


def parse_credits(value: Any, n_steps: int) -> tuple[float, ...] | None:
    """把 judge 输出的 ``credits`` 归一化成非负分数序列；长度必须等于步数且至少一项 > 0。

    布尔是 int 子类，显式排除；负数 / 缺项 / 全 0 / 非序列 → ``None``（不猜）。
    """
    if n_steps <= 0 or value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) != n_steps:
        return None
    scores: list[float] = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        if f < 0:
            return None
        scores.append(f)
    if not any(s > 0 for s in scores):
        return None
    return tuple(scores)


# ---------------------------------------------------------------- 组内重缩放

def rescale_credits(raw: Sequence[float]) -> tuple[float, ...] | None:
    """组内重缩放：非负分数 → 和为 1.0 的 credit；总和 ≤ 0 返回 ``None``（不猜）。"""
    values = tuple(float(x) for x in raw)
    total = sum(values)
    if total <= 0:
        return None
    return tuple(x / total for x in values)


def credits_from_citations(citations: Sequence[int], n_steps: int) -> tuple[float, ...] | None:
    """无逐步分数时，从关键 turn 推导 credit：关键步均分 1/k，其余 0；无关键步返回 ``None``。"""
    cited = set(citations)
    if not cited or n_steps <= 0:
        return None
    k = len(cited)
    return tuple(1.0 / k if (i + 1) in cited else 0.0 for i in range(n_steps))


def key_steps_from_citations(citations: Sequence[int], n_steps: int) -> tuple[bool, ...]:
    """``citation`` 指向的 turn 记为关键步（与每步一一对应）。"""
    cited = set(citations)
    return tuple((i + 1) in cited for i in range(n_steps))


# ---------------------------------------------------------------- 上下文组装

def build_self_credit_prompt(context: str, steps: Sequence[str]) -> str:
    """把 Self-Credit 的输入（任务上下文 + 每步输出）组装成 judge 的 user 消息。"""
    parts: list[str] = []
    if context:
        parts.append("TASK CONTEXT:\n" + context)
    numbered = "\n\n".join(
        f"STEP {i + 1}:\n{(step or '(empty)')}" for i, step in enumerate(steps)
    )
    parts.append("ROLLOUT STEPS:\n" + numbered)
    return "\n\n".join(parts)


# ---------------------------------------------------------------- 标注

def credit_steps(
    client: ApiClient,
    model_id: str,
    steps: Sequence[str],
    *,
    context: str = "",
) -> SelfCredit | None:
    """对一条多步 rollout（``context`` + ``steps`` 每步输出）做 Self-Credit 标注。

    调 off-the-shelf 模型自生成 summary + citation，把 citation 指向的 turn 记为关键步，
    credit 组内归一化（和为 1）。返回 :class:`SelfCredit`；判不了时返回 ``None``（不猜）：

    - API 调用失败/超时（``status != "ok"``）→ ``None``；
    - judge 输出解析不出合法 JSON → ``None``；
    - 无逐步 credit 且 citation 为空（judge 显式放弃 / 无法判）→ ``None``；
    - 空 rollout（无步）→ ``None``。
    """
    step_list = ["" if s is None else str(s) for s in steps]
    n = len(step_list)
    if n == 0:
        return None

    payload = build_self_credit_prompt(context, step_list)
    result = client.complete(
        model_id,
        [
            {"role": "system", "content": SELF_CREDIT_PROMPT},
            {"role": "user", "content": payload},
        ],
    )
    if getattr(result, "status", "error") != "ok":
        return None
    raw = _parse_json_object(getattr(result, "raw_output", "") or "")
    if raw is None:
        return None

    summary = _parse_summary(raw.get("summary"))
    citations = parse_citations(raw.get("citations"), n)
    raw_credits = parse_credits(raw.get("credits"), n)
    credits = rescale_credits(raw_credits) if raw_credits is not None else credits_from_citations(citations, n)
    if credits is None:
        return None

    return SelfCredit(
        summary=summary,
        citations=citations,
        credits=credits,
        key_steps=key_steps_from_citations(citations, n),
    )


def steps_from_trajectory(trajectory: Any) -> tuple[str, tuple[str, ...]]:
    """从 :class:`trajectory_store.Trajectory` 取 ``(context, steps)``。

    ``trajectory`` 只要求带 ``context`` / ``output`` 属性（不在模块顶层 import
    trajectory_store，避免把 torch 拽进 self_credit 的单测）。M2 当前采集的是**单步**
    轨迹，故 ``steps`` 退化为一步 ``(output,)``；真正的多步 rollout 直接把每步输出作为
    ``steps`` 传给 :func:`credit_steps`。
    """
    context = getattr(trajectory, "context", "") or ""
    output = getattr(trajectory, "output", None)
    step = "" if output is None else str(output)
    return context, (step,)


def credit_trajectory(client: ApiClient, model_id: str, trajectory: Any) -> SelfCredit | None:
    """对一条 :class:`trajectory_store.Trajectory` 做 Self-Credit 标注（桥接到单步）。"""
    context, steps = steps_from_trajectory(trajectory)
    return credit_steps(client, model_id, steps, context=context)


# ---------------------------------------------------------------- credit.jsonl 读写

def default_credit_path() -> Path:
    """credit.jsonl 默认路径：``AGENTROUTER_CREDIT_PATH`` 或 ``~/.cache/agentrouter/credit.jsonl``。"""
    override = os.environ.get(CREDIT_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "credit.jsonl"


def _credit_key(query_id: str, model_id: str) -> tuple[str, str]:
    return (query_id, model_id)


def credit_to_dict(query_id: str, model_id: str, result: SelfCredit | None) -> dict[str, Any]:
    """构造 credit.jsonl 的一行（``result=None`` 判不了时 ``credits`` 写 JSON null）。"""
    if result is None:
        return {
            "query_id": query_id,
            "model_id": model_id,
            "summary": None,
            "citations": [],
            "credits": None,
            "key_steps": [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    return {
        "query_id": query_id,
        "model_id": model_id,
        "summary": result.summary,
        "citations": list(result.citations),
        "credits": list(result.credits),
        "key_steps": list(result.key_steps),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def iter_credit_records(credit_path: Path | str) -> list[dict[str, Any]]:
    """按文件顺序读取 credit.jsonl 全部记录（缺失文件视为空）。"""
    path = Path(credit_path)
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


def load_credit_map(credit_path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(query_id, model_id): 最后一次 credit 记录}``，用于断点续标与去重。"""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for record in iter_credit_records(credit_path):
        latest[_credit_key(record["query_id"], record["model_id"])] = record
    return latest


# ---------------------------------------------------------------- 批量标注

@dataclass(frozen=True, slots=True)
class CreditSummary:
    """一次 credit_trajectories 的统计结果。"""

    credit_path: str
    trajectories: int
    credited: int
    skipped: int
    determined: int
    undetermined: int


def credit_trajectories(
    trajectories: Iterable[Any],
    client: ApiClient,
    *,
    model_id: str = DEFAULT_SELF_CREDIT_MODEL_ID,
    credit_path: Path | str,
    resume: bool = True,
    limit: int | None = None,
    delay: float = 0.0,
) -> CreditSummary:
    """对多条轨迹做 Self-Credit 标注并增量落盘 credit.jsonl。

    - ``resume``：跳过 credit.jsonl 里已标过的 ``(query_id, model_id)``（不重复付费）；
    - ``limit``：只处理前 N 条；
    - ``determined`` / ``undetermined``：``credits`` 是否判出来（``None`` 判不了）。

    边标边追加，中途崩溃不丢已完成的标注。
    """
    path = Path(credit_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple[str, str], dict[str, Any]] = load_credit_map(path) if resume else {}

    traj_list = list(trajectories)
    if limit is not None:
        traj_list = traj_list[:limit]

    credited = 0
    skipped = 0
    with path.open("a", encoding="utf-8") as f:
        for trajectory in traj_list:
            query_id = str(getattr(trajectory, "query_id", "") or "")
            if not query_id:
                continue
            key = _credit_key(query_id, model_id)
            if key in done:
                skipped += 1
                continue
            result = credit_trajectory(client, model_id, trajectory)
            line = credit_to_dict(query_id, model_id, result)
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            done[key] = line
            credited += 1
            if delay > 0:
                time.sleep(delay)

    final = load_credit_map(path)
    determined = sum(1 for r in final.values() if r.get("credits") is not None)
    undetermined = sum(1 for r in final.values() if r.get("credits") is None)
    return CreditSummary(
        credit_path=str(path),
        trajectories=len(traj_list),
        credited=credited,
        skipped=skipped,
        determined=determined,
        undetermined=undetermined,
    )


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m self_credit",
        description="M2 Self-Credit 自标注：读 trajectories.jsonl，真实调 off-the-shelf 模型自生成 summary+citation。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只标前 N 条轨迹（真实 API 一次/条；先用小 N 验证）。",
    )
    parser.add_argument(
        "--trajectories-path",
        default=None,
        help=f"轨迹 JSONL 路径（默认走 trajectory_store，~/.cache/agentrouter/trajectories.jsonl）。",
    )
    parser.add_argument(
        "--credit-path",
        default=None,
        help=f"credit.jsonl 落盘路径（默认 {default_credit_path()}）。",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_SELF_CREDIT_MODEL_ID,
        help="Self-Credit 标注模型画像 id（默认 judge 画像）。",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_SELF_CREDIT_TIMEOUT_S,
        help=f"单次标注超时秒数（默认 {DEFAULT_SELF_CREDIT_TIMEOUT_S}；超时判判不了）。",
    )
    parser.add_argument("--no-resume", action="store_true", help="无视已标过的轨迹，全量重标。")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="每次标注调用后的间隔秒数（默认 0；撞限流时设 3~5）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要读轨迹（trajectory_store → routing_eval → torch）。
    from trajectory_store import TrajectoryStore, default_trajectory_path

    trajectories_path = Path(args.trajectories_path) if args.trajectories_path else default_trajectory_path()
    credit_path = Path(args.credit_path) if args.credit_path else default_credit_path()

    store = TrajectoryStore(trajectories_path)
    trajectories = store.load()
    client = OpenAIApiClient(config.load_secrets(), timeout=args.timeout)

    summary = credit_trajectories(
        trajectories,
        client,
        model_id=args.model,
        credit_path=credit_path,
        resume=not args.no_resume,
        limit=args.limit,
        delay=args.delay,
    )

    print(f"trajectories_path : {trajectories_path}")
    print(f"credit_path       : {summary.credit_path}")
    print(f"候选轨迹数        : {summary.trajectories}")
    print(f"本次新标注        : {summary.credited}")
    print(f"跳过（已标过）    : {summary.skipped}")
    print(f"判出 credit       : {summary.determined}")
    print(f"判不了(credits=null): {summary.undetermined}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
