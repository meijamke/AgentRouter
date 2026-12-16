"""M2 Self-Credit 自标注 self_credit.py 的单测（fake client 注入，控制流真测，无网络无密钥）。

覆盖：
- _parse_json_object：合法 JSON / 代码块包裹 / 尾部杂文本拒绝 / 非对象 / 非 JSON；
- parse_citations：单个整数 / 列表 / 排序去重 / 越界丢弃 / bool 丢弃 / 非法丢弃；
- parse_credits：合法 / 长度不符 / 负数 / 全 0 / bool / 非序列 → None；
- rescale_credits：组内归一化、和为 1；总和 ≤ 0 → None；
- credits_from_citations / key_steps_from_citations；
- build_self_credit_prompt：上下文 + 编号步骤组装；
- credit_steps：determined（credits）+ determined（仅 citations）+ None 分支（status!=ok /
  不可解析 / 无 credit 且无 citation / 空步骤）；
- steps_from_trajectory / credit_trajectory：context→任务上下文、output→唯一一步；
- credit_to_dict / credit_trajectories：落盘 + resume 去重 + limit + 统计。
"""

from __future__ import annotations

import json
from pathlib import Path

import self_credit
from self_credit import (
    CreditSummary,
    SelfCredit,
    _parse_json_object,
    build_self_credit_prompt,
    credit_steps,
    credit_to_dict,
    credit_trajectories,
    credit_trajectory,
    credits_from_citations,
    key_steps_from_citations,
    parse_citations,
    parse_credits,
    rescale_credits,
    steps_from_trajectory,
)
from scoring_pipeline import ApiResult

CREDIT_MODEL = "model:deepseek-v4-pro:v1"


def _ok(text: str) -> ApiResult:
    return ApiResult(status="ok", raw_output=text)


class _FakeClient:
    """注入的 fake client：按顺序吐出预设 ApiResult，记录每次调用。"""

    def __init__(self, *results: ApiResult):
        self._results = list(results)
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, model_id, messages):
        self.calls.append((model_id, list(messages)))
        return self._results.pop(0)


def _trajectory(query_id="p1", context="task: solve it", output="did work"):
    class _T:
        def __init__(self, qid, ctx, out):
            self.query_id = qid
            self.context = ctx
            self.output = out

    return _T(query_id, context, output)


# ---------------------------------------------------------------- JSON 解析

def test_parse_json_object_plain():
    assert _parse_json_object('{"summary": "s"}') == {"summary": "s"}


def test_parse_json_object_code_fenced():
    text = '```json\n{"summary": "s", "citations": [1]}\n```'
    assert _parse_json_object(text) == {"summary": "s", "citations": [1]}


def test_parse_json_object_rejects_trailing_text():
    assert _parse_json_object('{"summary": "s"} extra') is None


def test_parse_json_object_rejects_non_object():
    assert _parse_json_object('["s"]') is None
    assert _parse_json_object("no json here") is None
    assert _parse_json_object("") is None
    assert _parse_json_object(None) is None


# ---------------------------------------------------------------- citations 解析

def test_parse_citations_single_int():
    assert parse_citations(2, 3) == (2,)


def test_parse_citations_list_sorts_and_dedups():
    assert parse_citations([3, 1, 3, 1], 4) == (1, 3)


def test_parse_citations_drops_out_of_range_and_bool():
    assert parse_citations([0, 1, 5, True], 4) == (1,)


def test_parse_citations_drops_non_numeric():
    assert parse_citations([1, "2", None, 2.0], 4) == (1, 2)


def test_parse_citations_ignores_bad_shapes():
    assert parse_citations("1,3", 4) == ()
    assert parse_citations(True, 4) == ()
    assert parse_citations(None, 4) == ()
    assert parse_citations([], 4) == ()
    assert parse_citations([2], 0) == ()


# ---------------------------------------------------------------- credits 解析

def test_parse_credits_valid():
    assert parse_credits([0.0, 0.6, 0.0], 3) == (0.0, 0.6, 0.0)


def test_parse_credits_rejects_wrong_length():
    assert parse_credits([0.5, 0.5], 3) is None


def test_parse_credits_rejects_negative_and_all_zero():
    assert parse_credits([-0.1, 0.5, 0.5], 3) is None
    assert parse_credits([0, 0, 0], 3) is None


def test_parse_credits_rejects_bool_and_non_sequence():
    assert parse_credits([True, 0.5, 0.5], 3) is None
    assert parse_credits(0.5, 1) is None
    assert parse_credits(None, 3) is None
    assert parse_credits("0.5", 1) is None


# ---------------------------------------------------------------- 组内重缩放

def test_rescale_credits_normalizes_to_one():
    assert rescale_credits((0.0, 2.0, 0.5)) == (0.0, 0.8, 0.2)
    assert rescale_credits((1.0, 1.0, 1.0, 1.0)) == (0.25, 0.25, 0.25, 0.25)


def test_rescale_credits_sum_about_one():
    credits = rescale_credits((0.1, 0.2, 0.7))
    assert abs(sum(credits) - 1.0) < 1e-9


def test_rescale_credits_none_on_zero_sum():
    assert rescale_credits((0.0, 0.0)) is None
    assert rescale_credits(()) is None


def test_credits_from_citations_uniform_over_key_steps():
    assert credits_from_citations((1, 3), 3) == (0.5, 0.0, 0.5)


def test_credits_from_citations_none_without_key_steps():
    assert credits_from_citations((), 3) is None


def test_key_steps_from_citations():
    assert key_steps_from_citations((2,), 3) == (False, True, False)
    assert key_steps_from_citations((), 3) == (False, False, False)


# ---------------------------------------------------------------- 提示词组装

def test_build_self_credit_prompt_includes_context_and_numbered_steps():
    msg = build_self_credit_prompt("task ctx", ["step one", "step two", ""])
    assert "TASK CONTEXT:" in msg
    assert "task ctx" in msg
    assert "ROLLOUT STEPS:" in msg
    assert "STEP 1:" in msg
    assert "step one" in msg
    assert "STEP 2:" in msg
    assert "step two" in msg
    assert "STEP 3:" in msg
    assert "(empty)" in msg


def test_build_self_credit_prompt_omits_empty_context():
    msg = build_self_credit_prompt("", ["a"])
    assert "TASK CONTEXT:" not in msg
    assert "a" in msg


# ---------------------------------------------------------------- credit_steps：determined

def test_credit_steps_with_credits_and_citations():
    client = _FakeClient(_ok('{"summary": "solved", "citations": [2], "credits": [0.0, 2.0, 0.5]}'))
    result = credit_steps(client, CREDIT_MODEL, ["a", "b", "c"], context="ctx")
    assert isinstance(result, SelfCredit)
    assert result.summary == "solved"
    assert result.citations == (2,)
    assert result.credits == (0.0, 0.8, 0.2)
    assert result.key_steps == (False, True, False)


def test_credit_steps_from_citations_only():
    client = _FakeClient(_ok('{"summary": "s", "citations": [1, 3], "credits": null}'))
    result = credit_steps(client, CREDIT_MODEL, ["a", "b", "c"])
    assert result.credits == (0.5, 0.0, 0.5)
    assert result.key_steps == (True, False, True)


def test_credit_steps_credits_without_citations_still_determined():
    client = _FakeClient(_ok('{"summary": "s", "citations": [], "credits": [1.0, 0.0, 0.0]}'))
    result = credit_steps(client, CREDIT_MODEL, ["a", "b", "c"])
    assert result.credits == (1.0, 0.0, 0.0)
    assert result.key_steps == (False, False, False)


def test_credit_steps_sends_prompt_and_payload():
    client = _FakeClient(_ok('{"summary": "s", "citations": [1], "credits": [1.0, 0.0]}'))
    credit_steps(client, CREDIT_MODEL, ["a", "b"], context="ctx")
    model_id, messages = client.calls[0]
    assert model_id == CREDIT_MODEL
    assert messages[0]["role"] == "system"
    assert "citations" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "ctx" in messages[1]["content"]
    assert "STEP 2:" in messages[1]["content"]


# ---------------------------------------------------------------- credit_steps：None 分支

def test_credit_steps_none_on_api_failure():
    client = _FakeClient(ApiResult(status="timeout", error="boom"))
    assert credit_steps(client, CREDIT_MODEL, ["a"]) is None


def test_credit_steps_none_on_unparseable_output():
    client = _FakeClient(_ok("not json at all"))
    assert credit_steps(client, CREDIT_MODEL, ["a"]) is None


def test_credit_steps_none_when_no_credit_and_no_citation():
    client = _FakeClient(_ok('{"summary": "s", "citations": [], "credits": null}'))
    assert credit_steps(client, CREDIT_MODEL, ["a"]) is None


def test_credit_steps_none_on_empty_steps():
    client = _FakeClient(_ok('{"summary": "s", "citations": [1], "credits": [1.0]}'))
    assert credit_steps(client, CREDIT_MODEL, []) is None
    assert len(client.calls) == 0  # 空 rollout 不该调 API


# ---------------------------------------------------------------- trajectory 桥接

def test_steps_from_trajectory_uses_context_and_output():
    context, steps = steps_from_trajectory(_trajectory(context="task here", output="out here"))
    assert context == "task here"
    assert steps == ("out here",)


def test_credit_trajectory_uses_context_and_output():
    client = _FakeClient(_ok('{"summary": "s", "citations": [1], "credits": [1.0]}'))
    result = credit_trajectory(client, CREDIT_MODEL, _trajectory(context="task ctx", output="out"))
    assert result is not None
    assert result.credits == (1.0,)
    assert result.key_steps == (True,)
    _, messages = client.calls[0]
    payload = messages[1]["content"]
    assert "task ctx" in payload
    assert "out" in payload


# ---------------------------------------------------------------- credit_to_dict

def test_credit_to_dict_determined():
    result = SelfCredit(summary="s", citations=(2,), credits=(0.0, 1.0), key_steps=(False, True))
    row = credit_to_dict("p1", CREDIT_MODEL, result)
    assert row["query_id"] == "p1"
    assert row["model_id"] == CREDIT_MODEL
    assert row["summary"] == "s"
    assert row["citations"] == [2]
    assert row["credits"] == [0.0, 1.0]
    assert row["key_steps"] == [False, True]
    assert "timestamp" in row


def test_credit_to_dict_undetermined():
    row = credit_to_dict("p1", CREDIT_MODEL, None)
    assert row["summary"] is None
    assert row["credits"] is None
    assert row["citations"] == []
    assert row["key_steps"] == []


# ---------------------------------------------------------------- credit_trajectories

def test_credit_trajectories_writes_and_counts(tmp_path: Path):
    credit = tmp_path / "credit.jsonl"
    client = _FakeClient(
        _ok('{"summary": "s1", "citations": [1], "credits": [1.0]}'),
        _ok('{"summary": "s2", "citations": [], "credits": null}'),
    )
    trajs = [_trajectory("p1"), _trajectory("p2")]
    summary = credit_trajectories(trajs, client, model_id=CREDIT_MODEL, credit_path=credit, resume=False)

    assert isinstance(summary, CreditSummary)
    assert summary.trajectories == 2
    assert summary.credited == 2
    assert summary.determined == 1
    assert summary.undetermined == 1

    lines = credit.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert [r["query_id"] for r in records] == ["p1", "p2"]
    assert records[0]["credits"] == [1.0]
    assert records[1]["credits"] is None


def test_credit_trajectories_resume_skips_existing(tmp_path: Path):
    credit = tmp_path / "credit.jsonl"
    client = _FakeClient(_ok('{"summary": "s", "citations": [1], "credits": [1.0]}'))
    first = credit_trajectories([_trajectory("p1")], client, model_id=CREDIT_MODEL, credit_path=credit, resume=False)
    assert first.credited == 1

    second = credit_trajectories(
        [_trajectory("p1"), _trajectory("p2")],
        _FakeClient(_ok('{"summary": "s2", "citations": [1], "credits": [1.0]}')),
        model_id=CREDIT_MODEL,
        credit_path=credit,
    )
    assert second.credited == 1
    assert second.skipped == 1
    assert second.determined == 2
    assert second.undetermined == 0
    assert len(client.calls) == 1  # 只有 p2 被重新调用一次


def test_credit_trajectories_limit_takes_first_n(tmp_path: Path):
    credit = tmp_path / "credit.jsonl"
    client = _FakeClient(
        _ok('{"summary": "s", "citations": [1], "credits": [1.0]}'),
        _ok('{"summary": "s", "citations": [1], "credits": [1.0]}'),
    )
    summary = credit_trajectories(
        [_trajectory("p1"), _trajectory("p2"), _trajectory("p3")],
        client,
        model_id=CREDIT_MODEL,
        credit_path=credit,
        resume=False,
        limit=2,
    )
    assert summary.trajectories == 2
    assert summary.credited == 2
    assert len(client.calls) == 2


def test_load_credit_map_skips_half_written_trailing_line(tmp_path: Path):
    # 半写行读入不崩，已标记录保留 → 断点续标不失效。
    credit = tmp_path / "credit.jsonl"
    credit.write_text(
        '{"query_id": "p1", "model_id": "m1", "credits": [1.0]}\n'
        '{"query_id": "p2", "model_id": "m1", "credit',  # 半写行
        encoding="utf-8",
    )
    latest = self_credit.load_credit_map(credit)
    assert set(latest) == {("p1", "m1")}
    assert latest[("p1", "m1")]["credits"] == [1.0]