"""答案表跑分管道（docs/M1-详细设计.md §3、§10 工单④a）。

把 TwinRouterBench 的每个 router-visible ``prefix``（messages）灌给三档模型
（Qwen2.5-7B / Qwen2.5-32B / DeepSeek-V4.1-Flash，见 config.MODEL_TIERS），每次真实 API 调用记录：

- ``raw_output``：模型原始输出（供④b 判 correct）；
- ``input_tokens`` / ``output_tokens``：API ``usage`` 字段；
- ``latency_ms``：云侧实测延迟（仅供延迟对比、不进 V）；
- ``tool_calls`` / ``finish_reason`` / ``error``：辅助字段，④b / 排障用。

结果以 JSONL **增量追加**到 ``runs.jsonl``（默认
``~/.cache/agentrouter/runs.jsonl``，可被环境变量 ``AGENTROUTER_RUNS_PATH`` 覆盖），
并用 :func:`build_answer_table` 把 tokens + latency 填进 ``answer_table``
（``correct`` 先占位为 ``None``，④b 再回填）。

关键点：

- **真实 API，严禁 mock**：key 走 :func:`config.load_secrets`（工单②），不回退环境变量；
- **超时即失败**：默认 45s，超时/异常记为 ``status != "ok"``；
- **断点续跑**：已跑过的 ``(prefix_id, model_id)`` 不重复调用（不重复付费）；
  ``--retry-failed`` 仅重跑 ``status != "ok"`` 的条目。

用法：``python -m scoring_pipeline --limit 100``（先跑 100 条子集）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

from openai import APITimeoutError, OpenAI

import config
from answer_table import AnswerEntry, AnswerTable, new_answer_table
from storage import iter_jsonl

# 环境变量：覆盖 runs.jsonl 的默认落盘路径（仓库外，不进 git）。
RUNS_ENV = "AGENTROUTER_RUNS_PATH"

# 默认超时（秒）：超时即失败（AGENTS.md §4.6）。
DEFAULT_TIMEOUT_S = 45.0


# ---------------------------------------------------------------- 落盘路径

def default_runs_path() -> Path:
    """runs.jsonl 默认路径：``AGENTROUTER_RUNS_PATH`` 或 ``~/.cache/agentrouter/runs.jsonl``。"""
    override = os.environ.get(RUNS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "runs.jsonl"


# ---------------------------------------------------------------- 消息规范化

def normalize_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把 TwinRouterBench 的 raw messages 规范化成 OpenAI Chat Completions 可接受的格式。

    - ``content`` 为多模态 parts 列表时，拍平成纯文本（数据里全是 ``{"type":"text"}`` 段）；
    - ``content`` 为 ``None``（assistant 只含 ``tool_calls`` 时）补成空串；
    - 丢弃旧版 ``function_call`` 字段，只保留 ``tool_calls``（去掉多余 ``index``，``arguments`` 非字符串时序列化）；
    - 只透传已知字段，避免上游多出的键让 endpoint 拒绝请求。
    """
    cleaned: list[dict[str, Any]] = []
    for raw in messages:
        role = raw.get("role")
        if not role:
            continue
        msg: dict[str, Any] = {"role": role}

        content = raw.get("content")
        if isinstance(content, list):
            msg["content"] = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
            )
        elif content is None:
            msg["content"] = ""
        else:
            msg["content"] = content

        if role == "assistant":
            tool_calls = raw.get("tool_calls")
            if tool_calls:
                normalized: list[dict[str, Any]] = []
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") or {}
                    arguments = fn.get("arguments", "")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    normalized.append(
                        {
                            "id": tc.get("id", ""),
                            "type": tc.get("type", "function"),
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": arguments,
                            },
                        }
                    )
                msg["tool_calls"] = normalized
        elif role == "tool":
            msg["tool_call_id"] = raw.get("tool_call_id", "")

        cleaned.append(msg)
    return cleaned


# ---------------------------------------------------------------- API 客户端

@dataclass(frozen=True, slots=True)
class ApiResult:
    """单次真实调用的结果（成功或失败均记录，供管道落盘）。"""

    status: str  # "ok" | "timeout" | "error"
    raw_output: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str | None = None
    error: str | None = None


class ApiClient(Protocol):
    """可 mock 的 API 客户端接口（管道只依赖此协议，单测注入 fake）。"""

    def complete(self, model_id: str, messages: Sequence[Mapping[str, Any]]) -> ApiResult:
        """对某模型画像 id 跑一次 chat completion，返回结构化的结果。"""


class OpenAIApiClient:
    """真实 OpenAI-compatible 客户端：按 profile 的 endpoint 选 baseURL 与 key。"""

    def __init__(self, secrets: config.Secrets, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self._secrets = secrets
        self._timeout = timeout
        self._clients: dict[str, OpenAI] = {}
        self._api_keys = {
            "siliconflow": secrets.siliconflow_api_key,
            "original": secrets.original_api_key,
        }

    def _redact(self, text: str) -> str:
        """打码任何可能混入异常信息的密钥，绝不把 key 落盘。"""
        for key in (self._secrets.siliconflow_api_key, self._secrets.original_api_key):
            if key:
                text = text.replace(key, "***")
        return text

    def _client_for(self, endpoint: str) -> OpenAI:
        if endpoint not in self._clients:
            self._clients[endpoint] = OpenAI(
                base_url=config.ENDPOINTS[endpoint],
                api_key=self._api_keys[endpoint],
                timeout=self._timeout,
                max_retries=0,  # 超时 45s 判失败 = 单次尝试，不自动重试（避免重复付费/拖延）。
            )
        return self._clients[endpoint]

    def complete(self, model_id: str, messages: Sequence[Mapping[str, Any]]) -> ApiResult:
        profile = config.MODEL_PROFILES[model_id]
        client = self._client_for(profile.endpoint)
        start = time.perf_counter()

        def _elapsed() -> float:
            return (time.perf_counter() - start) * 1000.0

        try:
            response = client.chat.completions.create(
                model=profile.api_model,
                messages=list(messages),
            )
            latency = _elapsed()
            if not response.choices:
                return ApiResult(status="error", latency_ms=latency, error="empty choices")

            choice = response.choices[0]
            message = choice.message

            tool_calls: list[dict[str, Any]] = []
            for tc in message.tool_calls or []:
                fn = getattr(tc, "function", None)
                tool_calls.append(
                    {
                        "id": getattr(tc, "id", ""),
                        "type": getattr(tc, "type", "function"),
                        "function": {
                            "name": getattr(fn, "name", "") if fn else "",
                            "arguments": getattr(fn, "arguments", "") if fn else "",
                        },
                    }
                )

            # 不同 openai SDK 版本/网关对 usage 字段命名不一：
            # 经典名 prompt_tokens/completion_tokens，新名 input_tokens/output_tokens，这里都兼容。
            usage = response.usage
            input_tokens = 0
            output_tokens = 0
            if usage:
                # 用 is None 判断而非 `or`：0 是合法 token 数（如空输入/空输出），
                # `or` 会把 0 短路到 fallback，静默多记 token（口径失真）。
                input_tokens = getattr(usage, "input_tokens", None)
                if input_tokens is None:
                    input_tokens = getattr(usage, "prompt_tokens", None)
                if input_tokens is None:
                    input_tokens = 0
                output_tokens = getattr(usage, "output_tokens", None)
                if output_tokens is None:
                    output_tokens = getattr(usage, "completion_tokens", None)
                if output_tokens is None:
                    output_tokens = 0

            return ApiResult(
                status="ok",
                raw_output=getattr(message, "content", None) or "",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                tool_calls=tuple(tool_calls),
                finish_reason=choice.finish_reason,
            )
        except APITimeoutError as exc:  # 超时即失败（45s）
            return ApiResult(
                status="timeout",
                latency_ms=_elapsed(),
                error=self._redact(str(exc))[:500],
            )
        except Exception as exc:  # noqa: BLE001 - 网络/鉴权/服务端/解析错误统一记 error，不中断整批跑分
            return ApiResult(
                status="error",
                latency_ms=_elapsed(),
                error=self._redact(str(exc))[:500],
            )


# ---------------------------------------------------------------- runs.jsonl 读写

def _run_key(prefix_id: str, model_id: str) -> tuple[str, str]:
    return (prefix_id, model_id)


def _run_line(prefix_id: str, model_id: str, result: ApiResult, profile) -> dict[str, Any]:
    """构造一条 run 记录（JSON 对象，直接写入 runs.jsonl 的一行）。"""
    return {
        "prefix_id": prefix_id,
        "model_id": model_id,
        "api_model": profile.api_model,
        "endpoint": profile.endpoint,
        "status": result.status,
        "raw_output": result.raw_output,
        "tool_calls": list(result.tool_calls) if result.tool_calls else None,
        "finish_reason": result.finish_reason,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": result.latency_ms,
        "error": result.error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def iter_run_records(runs_path: Path | str) -> list[dict[str, Any]]:
    """按文件顺序读取 runs.jsonl 全部记录（缺失文件视为空；半写/非法行跳过）。"""
    return iter_jsonl(runs_path)


def load_run_map(runs_path: Path | str) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(prefix_id, model_id): 最后一次 run 记录}``，用于断点续跑与去重。"""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for record in iter_run_records(runs_path):
        latest[_run_key(record["prefix_id"], record["model_id"])] = record
    return latest


def build_answer_table(runs: Iterable[dict[str, Any]]) -> AnswerTable:
    """从 run 记录填 ``answer_table[prefix][model_id] = AnswerEntry``。

    ``correct`` 一律占位 ``None``（④b 回填）；tokens / latency 取自 run 记录。
    同一 ``(prefix, model)`` 出现多次时，后到的记录覆盖先到（last-wins）。
    """
    table: AnswerTable = new_answer_table()
    for run in runs:
        prefix_id = run["prefix_id"]
        model_id = run["model_id"]
        table.setdefault(prefix_id, {})[model_id] = AnswerEntry(
            correct=None,
            input_tokens=int(run.get("input_tokens", 0) or 0),
            output_tokens=int(run.get("output_tokens", 0) or 0),
            latency_ms=float(run.get("latency_ms", 0.0) or 0.0),
        )
    return table


# ---------------------------------------------------------------- 管道

@dataclass(frozen=True, slots=True)
class RunSummary:
    """一次 run_pipeline 的统计结果。"""

    runs_path: str
    prefixes: int
    expected_calls: int
    new_calls: int
    skipped: int
    final_ok: int
    final_failed: int


def _prefix_id(record: Mapping[str, Any], index: int) -> str:
    """优先用记录自带 ``id``，缺失时回退到行号（保证键稳定、可断点续跑）。"""
    for key in ("id", "prefix_id"):
        value = record.get(key)
        if value:
            return str(value)
    return f"row_{index}"


def run_pipeline(
    records: Iterable[Mapping[str, Any]],
    model_ids: Iterable[str],
    client: ApiClient,
    runs_path: Path | str,
    *,
    resume: bool = True,
    retry_failed: bool = False,
    limit: int | None = None,
    delay: float = 0.0,
) -> RunSummary:
    """把 ``records``（question_bank 记录）逐个前缀 × 逐个模型跑分并增量落盘。

    - ``resume``：跳过 ``runs.jsonl`` 里已存在的 ``(prefix_id, model_id)``；
    - ``retry_failed``：仅跳过 ``status == "ok"`` 的既有条目，重跑失败/超时；
    - ``limit``：只处理前 N 个前缀（用于「先取 100 条子集」）。

    结果**边跑边追加**到 ``runs_path``，中途崩溃不丢已完成的调用。
    """
    path = Path(runs_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple[str, str], dict[str, Any]] = load_run_map(path) if resume else {}

    model_list = list(model_ids)
    record_list = list(records)
    if limit is not None:
        record_list = record_list[:limit]

    new_calls = 0
    skipped = 0
    with path.open("a", encoding="utf-8") as f:
        for index, record in enumerate(record_list):
            prefix_id = _prefix_id(record, index)
            messages = normalize_messages(record.get("messages") or [])
            for model_id in model_list:
                key = _run_key(prefix_id, model_id)
                existing = done.get(key)
                if existing is not None and (not retry_failed or existing.get("status") == "ok"):
                    skipped += 1
                    continue

                result = client.complete(model_id, messages)
                profile = config.MODEL_PROFILES[model_id]
                line = _run_line(prefix_id, model_id, result, profile)
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
                new_calls += 1
                done[key] = line
                if delay > 0:
                    time.sleep(delay)

    final = load_run_map(path)
    final_ok = sum(1 for r in final.values() if r.get("status") == "ok")
    final_failed = len(final) - final_ok
    return RunSummary(
        runs_path=str(path),
        prefixes=len(record_list),
        expected_calls=len(record_list) * len(model_list),
        new_calls=new_calls,
        skipped=skipped,
        final_ok=final_ok,
        final_failed=final_failed,
    )


# ---------------------------------------------------------------- CLI

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scoring_pipeline",
        description="答案表跑分管道：prefix × 3 模型 → runs.jsonl（真实 API，断点续跑）。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只处理前 N 个前缀（先取 100 条子集用 --limit 100）。",
    )
    parser.add_argument(
        "--runs-path",
        default=None,
        help=f"runs.jsonl 落盘路径（默认 {default_runs_path()}，或环境变量 AGENTROUTER_RUNS_PATH）。",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="TwinRouterBench 数据目录（默认走 twinrouterbench.paths）。",
    )
    parser.add_argument(
        "--model-id",
        action="append",
        default=None,
        help="只跑指定模型画像 id（可重复；默认三档全跑）。",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="重跑 status != ok 的既有条目（默认只跳过已跑过的，不重复付费）。",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="无视已有 runs.jsonl，从头全跑（会重复付费，慎用）。",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"单次调用超时秒数（默认 {DEFAULT_TIMEOUT_S}，超时判失败）。",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="每次调用之间的间隔秒数（默认 0；撞限流/429 时设 2~5 更温和）。",
    )
    return parser


def default_scoring_model_ids() -> list[str]:
    """跑分默认候选 = 全部真实单模型画像（排除虚拟复合画像）。

    复合画像（``kind == "composite"``）无单一 API 模型 / endpoint，不能走真实 API 跑分。
    """
    return [m for m, p in config.MODEL_PROFILES.items() if not p.is_composite]


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 延迟 import：CLI 才需要数据加载器，单测/库可用时不碰数据目录。
    from twinrouterbench.loader import load_question_bank

    records = load_question_bank(data_dir=args.data_dir)
    model_ids = args.model_id if args.model_id else default_scoring_model_ids()
    runs_path = Path(args.runs_path) if args.runs_path else default_runs_path()

    summary = run_pipeline(
        records,
        model_ids,
        OpenAIApiClient(config.load_secrets(), timeout=args.timeout),
        runs_path,
        resume=not args.no_resume,
        retry_failed=args.retry_failed,
        limit=args.limit,
        delay=args.delay,
    )

    print(f"runs_path     : {summary.runs_path}")
    print(f"前缀数        : {summary.prefixes}")
    print(f"期望调用数    : {summary.expected_calls}")
    print(f"本次新调用    : {summary.new_calls}")
    print(f"跳过（已跑过）: {summary.skipped}")
    print(f"落盘后 ok     : {summary.final_ok}")
    print(f"落盘后失败    : {summary.final_failed}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())