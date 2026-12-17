"""scoring_pipeline.py 跑分管道的单测（mock API 客户端，无网络无密钥）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import config
from answer_table import AnswerEntry
from scoring_pipeline import (
    ApiResult,
    OpenAIApiClient,
    build_answer_table,
    default_runs_path,
    default_scoring_model_ids,
    load_run_map,
    normalize_messages,
    run_pipeline,
)


# ---------------------------------------------------------------- normalize_messages


def test_normalize_keeps_string_content_and_role():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    assert normalize_messages(msgs) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_normalize_flattens_multimodal_text_parts():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
    ]
    assert normalize_messages(msgs) == [{"role": "user", "content": "ab"}]


def test_normalize_null_content_becomes_empty_string():
    msgs = [{"role": "assistant", "content": None, "tool_calls": []}]
    assert normalize_messages(msgs) == [{"role": "assistant", "content": ""}]


def test_normalize_drops_legacy_function_call_and_cleans_tool_calls():
    msgs = [
        {
            "role": "assistant",
            "content": "lets go",
            "function_call": {"name": "bash", "arguments": "{}"},
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
                }
            ],
        }
    ]
    out = normalize_messages(msgs)
    assert out == [
        {
            "role": "assistant",
            "content": "lets go",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"cmd":"ls"}'},
                }
            ],
        }
    ]
    # 旧版 function_call 字段不得透传。
    assert "function_call" not in out[0]


def test_normalize_stringifies_non_string_arguments():
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}
            ],
        }
    ]
    out = normalize_messages(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'


def test_normalize_keeps_tool_call_id():
    msgs = [{"role": "tool", "content": "<output/>", "tool_call_id": "call_9"}]
    assert normalize_messages(msgs) == [
        {"role": "tool", "content": "<output/>", "tool_call_id": "call_9"}
    ]


def test_normalize_skips_missing_role():
    assert normalize_messages([{"content": "orphan"}]) == []


# ---------------------------------------------------------------- fake client


def _record(idx: int) -> dict:
    return {
        "id": f"case_{idx}",
        "benchmark": "qmsum",
        "messages": [{"role": "user", "content": f"prefix {idx}"}],
    }


class FakeClient:
    """mock 一个 API 客户端：记录每次调用并回传预设结果。"""

    def __init__(self, results: dict[str, ApiResult] | None = None) -> None:
        self.calls: list[tuple[str, list[dict]]] = []
        self.results = results or {}

    def complete(self, model_id: str, messages) -> ApiResult:
        self.calls.append((model_id, list(messages)))
        return self.results.get(
            model_id,
            ApiResult(
                status="ok",
                raw_output=f"out:{model_id}",
                input_tokens=10,
                output_tokens=5,
                latency_ms=50.0,
            ),
        )


_MODELS = ["model:qwen2.5-7b:v1", "model:qwen2.5-32b:v1"]


# ---------------------------------------------------------------- run_pipeline


def test_pipeline_writes_runs_and_fills_answer_table(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    fake = FakeClient()
    summary = run_pipeline([_record(0), _record(1)], _MODELS, fake, runs)

    assert summary.new_calls == 4
    assert summary.skipped == 0
    assert summary.prefixes == 2

    records = json.loads((runs).read_text(encoding="utf-8").strip().splitlines()[0])
    assert records["prefix_id"] == "case_0"
    assert records["raw_output"].startswith("out:model:")
    assert records["input_tokens"] == 10
    assert records["output_tokens"] == 5
    assert records["latency_ms"] == 50.0
    assert records["status"] == "ok"

    # 4 行 = 2 prefix × 2 model。
    lines = [l for l in runs.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 4

    # 填 answer_table：correct 先占位 None，tokens+latency 已填。
    table = build_answer_table(json.loads(l) for l in lines)
    entry: AnswerEntry = table["case_0"]["model:qwen2.5-7b:v1"]
    assert entry.correct is None
    assert entry.input_tokens == 10
    assert entry.output_tokens == 5
    assert entry.latency_ms == 50.0


def test_pipeline_limit_restricts_prefixes(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    fake = FakeClient()
    summary = run_pipeline([_record(0), _record(1), _record(2)], _MODELS, fake, runs, limit=1)
    assert summary.prefixes == 1
    assert summary.new_calls == 2  # 1 prefix × 2 model


def test_resume_skips_done_and_never_repays(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    # 预置一条已跑通的 (case_0, qwen3-8b)。
    run_pipeline([_record(0)], ["model:qwen2.5-7b:v1"], FakeClient(), runs)

    fake = FakeClient()
    # 二次运行全部 2×2：应只补跑剩余 3 个，不重复调用已跑过的。
    summary = run_pipeline([_record(0), _record(1)], _MODELS, fake, runs)
    assert summary.new_calls == 3
    assert summary.skipped == 1
    called_models = [m for m, _ in fake.calls]
    assert called_models == [
        "model:qwen2.5-32b:v1",  # case_0 的第二个模型（新）
        "model:qwen2.5-7b:v1",   # case_1
        "model:qwen2.5-32b:v1",  # case_1
    ]

    # 第三次运行：全部跳过，0 新增 → 不重复付费。
    fake2 = FakeClient()
    summary3 = run_pipeline([_record(0), _record(1)], _MODELS, fake2, runs)
    assert summary3.new_calls == 0
    assert summary3.skipped == 4


def test_retry_failed_only_reruns_failures(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    ok = ApiResult(status="ok", raw_output="good", input_tokens=1, output_tokens=1, latency_ms=1.0)
    failed = ApiResult(status="timeout", latency_ms=45000.0, error="timed out")

    # 第一次运行用一个会失败的 fake 写入两条：case_0 成功、case_1 超时。
    fake1 = FakeClient({
        "model:qwen2.5-7b:v1": ok,
        "model:qwen2.5-32b:v1": failed,
    })
    run_pipeline([_record(0), _record(1)], _MODELS, fake1, runs)

    # retry_failed：case_0 两条 ok 都跳过，case_1 两条 failed 都重跑。
    fake2 = FakeClient({m: ok for m in _MODELS})
    summary = run_pipeline([_record(0), _record(1)], _MODELS, fake2, runs, retry_failed=True)
    assert summary.new_calls == 2
    assert summary.skipped == 2

    final = load_run_map(runs)
    assert all(r["status"] == "ok" for r in final.values())


def test_timeout_result_is_recorded_with_failure_status(tmp_path: Path):
    runs = tmp_path / "runs.jsonl"
    fake = FakeClient({"model:qwen2.5-7b:v1": ApiResult(status="timeout", latency_ms=45000.0, error="x")})
    run_pipeline([_record(0)], ["model:qwen2.5-7b:v1"], fake, runs)

    line = json.loads(runs.read_text(encoding="utf-8").strip())
    assert line["status"] == "timeout"
    assert line["raw_output"] == ""
    assert line["error"] == "x"

    table = build_answer_table([line])
    assert table["case_0"]["model:qwen2.5-7b:v1"].correct is None


# ---------------------------------------------------------------- 路径 & 杂项


def test_default_runs_path_env_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENTROUTER_RUNS_PATH", "/tmp/custom_runs.jsonl")
    assert default_runs_path() == Path("/tmp/custom_runs.jsonl")


def test_default_runs_path_falls_back_to_home_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AGENTROUTER_RUNS_PATH", raising=False)
    assert default_runs_path() == Path.home() / ".cache" / "agentrouter" / "runs.jsonl"


def test_default_scoring_model_ids_excludes_composite():
    from config import MODEL_PROFILES, MOA_ID

    ids = default_scoring_model_ids()
    # 复合画像（虚拟、无单一 API 模型/endpoint）不进真实 API 跑分默认候选。
    assert MOA_ID not in ids
    assert MOA_ID in MODEL_PROFILES
    # 三档 + judge 仍在默认候选里。
    assert "model:deepseek-v4-pro:v1" in ids
    assert all(not MODEL_PROFILES[m].is_composite for m in ids)


def test_load_run_map_missing_file_returns_empty(tmp_path: Path):
    assert load_run_map(tmp_path / "nope.jsonl") == {}


def test_load_run_map_skips_half_written_trailing_line(tmp_path: Path):
    # 进程写一行写到一半被 kill 留下的半写行：续跑读入不崩，已完成的记录保留。
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        '{"prefix_id": "case_0", "model_id": "m1", "status": "ok"}\n'
        '{"prefix_id": "case_1", "model_id": "m1", "statu',  # 半写行
        encoding="utf-8",
    )
    latest = load_run_map(runs)
    assert set(latest) == {("case_0", "m1")}
    assert latest[("case_0", "m1")]["status"] == "ok"


# ---------------------------------------------------------------- OpenAIApiClient.complete（T3）

WEAK_ID = "model:qwen2.5-7b:v1"  # siliconflow endpoint，非复合画像


def _secrets() -> config.Secrets:
    return config.Secrets(siliconflow_api_key="sk-sf-123", original_api_key="sk-ori-456")


def _ok_response(content: str = "answer", *, usage=None, tool_calls=None, finish_reason: str = "stop"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class _FakeCompletions:
    """记录 create 调用并回传预设 response 或抛预设异常。"""

    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


def _client_with(response=None, exc=None):
    """构造 OpenAIApiClient，把 ``_client_for`` 换成固定 fake 客户端，返回 (client, completions)。"""
    client = OpenAIApiClient(_secrets())
    completions = _FakeCompletions(response=response, exc=exc)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    client._client_for = lambda endpoint: fake
    return client, completions


def test_openai_client_complete_parses_new_usage_naming():
    usage = SimpleNamespace(input_tokens=12, output_tokens=7)
    client, completions = _client_with(response=_ok_response("hi", usage=usage))
    result = client.complete(WEAK_ID, [{"role": "user", "content": "q"}])

    assert result.status == "ok"
    assert result.raw_output == "hi"
    assert result.input_tokens == 12
    assert result.output_tokens == 7
    assert result.finish_reason == "stop"
    # 按画像 api_model 与 messages 透传（非复合画像 id）。
    assert completions.calls[0]["model"] == config.MODEL_PROFILES[WEAK_ID].api_model
    assert completions.calls[0]["messages"] == [{"role": "user", "content": "q"}]


def test_openai_client_complete_falls_back_to_legacy_usage_naming():
    # 旧 SDK/网关用 prompt_tokens/completion_tokens，兼容回退。
    usage = SimpleNamespace(prompt_tokens=30, completion_tokens=9)
    client, _ = _client_with(response=_ok_response("hi", usage=usage))
    result = client.complete(WEAK_ID, [{"role": "user", "content": "q"}])

    assert result.input_tokens == 30
    assert result.output_tokens == 9


def test_openai_client_complete_extracts_tool_calls():
    fn = SimpleNamespace(name="bash", arguments='{"cmd":"ls"}')
    tc = SimpleNamespace(id="call_1", type="function", function=fn)
    client, _ = _client_with(response=_ok_response("", tool_calls=[tc]))
    result = client.complete(WEAK_ID, [])

    assert result.tool_calls == (
        {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}},
    )


def test_openai_client_complete_empty_choices_is_error():
    client, _ = _client_with(response=SimpleNamespace(choices=[], usage=None))
    result = client.complete(WEAK_ID, [])
    assert result.status == "error"
    assert result.error == "empty choices"


def test_openai_client_complete_timeout_is_timeout():
    from openai import APITimeoutError

    import httpx

    exc = APITimeoutError(request=httpx.Request("POST", "https://api.example.com/v1"))
    client, _ = _client_with(exc=exc)
    result = client.complete(WEAK_ID, [])
    assert result.status == "timeout"


def test_openai_client_complete_exception_masks_secret():
    client, _ = _client_with(exc=RuntimeError("boom with sk-sf-123 in message"))
    result = client.complete(WEAK_ID, [])
    assert result.status == "error"
    assert "sk-sf-123" not in result.error
    assert "***" in result.error


def test_openai_client_redact_masks_all_secrets():
    client = OpenAIApiClient(_secrets())
    assert client._redact("k=sk-sf-123, other=sk-ori-456") == "k=***, other=***"
    assert client._redact("no secret here") == "no secret here"