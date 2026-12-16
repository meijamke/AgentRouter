"""M2 WPM 进度判断 wpm.py 的单测（fake client 注入，控制流真测，无网络无密钥）。

覆盖：
- parse_signal：三态映射 + 非法/非字符串 → None；
- _parse_wpm_json：合法 JSON / 代码块包裹 / 尾部杂文本拒绝 / 非 JSON → None；
- _parse_confidence：[0,1] 数字 / 越界 / bool / 非数字 → float 或 None；
- build_wpm_user_message：系统提示词 + 历史 + 当前输出三段组装；
- judge_step：三态判定 + None 分支（status!=ok / 不可解析 / signal 为 null / 缺失 / 非法）；
- judge_trajectory：context→任务上下文、output→当前输出；
- judge_trajectories：落盘 + resume 去重 + 统计。
"""

from __future__ import annotations

import json
from pathlib import Path

import wpm
from wpm import (
    ProgressJudgment,
    ProgressSignal,
    ProgressSummary,
    _parse_confidence,
    _parse_wpm_json,
    build_wpm_user_message,
    judge_step,
    judge_trajectories,
    judge_trajectory,
    parse_signal,
)
from scoring_pipeline import ApiResult

WPM_MODEL = "model:deepseek-v4.1-flash:v1"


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


# ---------------------------------------------------------------- 三态映射


def test_parse_signal_three_states():
    assert parse_signal("progressed") is ProgressSignal.PROGRESSED
    assert parse_signal("stalled") is ProgressSignal.STALLED
    assert parse_signal("regressed") is ProgressSignal.REGRESSED


def test_parse_signal_tolerates_case_and_whitespace():
    assert parse_signal("  PROGRESSED  ") is ProgressSignal.PROGRESSED
    assert parse_signal("Stalled") is ProgressSignal.STALLED


def test_parse_signal_none_branch():
    assert parse_signal(None) is None
    assert parse_signal("") is None
    assert parse_signal("made up") is None
    assert parse_signal(1) is None
    assert parse_signal({"signal": "progressed"}) is None


# ---------------------------------------------------------------- JSON 解析


def test_parse_wpm_json_plain_object():
    assert _parse_wpm_json('{"signal": "progressed"}') == {"signal": "progressed"}


def test_parse_wpm_json_code_fenced():
    text = '```json\n{"signal": "stalled", "confidence": 0.5}\n```'
    assert _parse_wpm_json(text) == {"signal": "stalled", "confidence": 0.5}


def test_parse_wpm_json_rejects_trailing_text():
    # 只接受「正好落在一个 JSON 对象上」；后面还有内容视为不可靠。
    assert _parse_wpm_json('{"signal": "progressed"} extra') is None


def test_parse_wpm_json_rejects_non_object():
    assert _parse_wpm_json('["progressed"]') is None
    assert _parse_wpm_json("no json here") is None
    assert _parse_wpm_json("") is None
    assert _parse_wpm_json(None) is None


# ---------------------------------------------------------------- 置信度


def test_parse_confidence_valid_range():
    assert _parse_confidence(0) == 0.0
    assert _parse_confidence(1) == 1.0
    assert _parse_confidence(0.5) == 0.5
    assert _parse_confidence(1.0) == 1.0


def test_parse_confidence_invalid():
    assert _parse_confidence(-0.1) is None
    assert _parse_confidence(1.5) is None
    assert _parse_confidence(True) is None  # bool 是 int 子类，排除
    assert _parse_confidence("0.5") is None
    assert _parse_confidence(None) is None


# ---------------------------------------------------------------- 上下文组装


def test_build_wpm_user_message_includes_all_sections():
    msg = build_wpm_user_message(
        system="sys prompt",
        history=[
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        current_output="new step",
    )
    assert "TASK SYSTEM INSTRUCTIONS:" in msg
    assert "sys prompt" in msg
    assert "CONVERSATION HISTORY SO FAR:" in msg
    assert "[user]" in msg
    assert "[assistant]" in msg
    assert "CURRENT STEP OUTPUT:" in msg
    assert "new step" in msg


def test_build_wpm_user_message_marks_empty_output():
    msg = build_wpm_user_message("", [], "")
    assert "(empty)" in msg
    assert "TASK SYSTEM INSTRUCTIONS:" not in msg  # 空系统提示词不写段


# ---------------------------------------------------------------- judge_step：三态


def test_judge_step_progressed():
    client = _FakeClient(_ok('{"signal": "progressed", "confidence": 0.9, "reason": "advances"}'))
    j = judge_step(client, WPM_MODEL, system="s", history=[], current_output="out")
    assert j.signal is ProgressSignal.PROGRESSED
    assert j.confidence == 0.9
    assert j.reason == "advances"


def test_judge_step_stalled_and_regressed():
    stalled = _FakeClient(_ok('{"signal": "stalled"}'))
    assert judge_step(stalled, WPM_MODEL, system="", history=[], current_output="x").signal is ProgressSignal.STALLED
    regressed = _FakeClient(_ok('{"signal": "regressed"}'))
    assert judge_step(regressed, WPM_MODEL, system="", history=[], current_output="x").signal is ProgressSignal.REGRESSED


def test_judge_step_sends_wpm_prompt_and_payload():
    client = _FakeClient(_ok('{"signal": "stalled"}'))
    judge_step(client, WPM_MODEL, system="sys", history=[{"role": "user", "content": "q"}], current_output="out")
    model_id, messages = client.calls[0]
    assert model_id == WPM_MODEL
    assert messages[0]["role"] == "system"
    assert "progressed" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "sys" in messages[1]["content"]
    assert "out" in messages[1]["content"]


# ---------------------------------------------------------------- judge_step：None 分支


def test_judge_step_none_on_api_failure():
    client = _FakeClient(ApiResult(status="timeout", error="boom"))
    j = judge_step(client, WPM_MODEL, system="", history=[], current_output="out")
    assert j.signal is None
    assert "boom" in j.reason


def test_judge_step_none_on_unparseable_output():
    client = _FakeClient(_ok("not json at all"))
    j = judge_step(client, WPM_MODEL, system="", history=[], current_output="out")
    assert j.signal is None


def test_judge_step_none_on_null_signal():
    client = _FakeClient(_ok('{"signal": null, "reason": "cannot tell"}'))
    j = judge_step(client, WPM_MODEL, system="", history=[], current_output="out")
    assert j.signal is None


def test_judge_step_none_on_missing_signal():
    client = _FakeClient(_ok('{"confidence": 0.5}'))
    j = judge_step(client, WPM_MODEL, system="", history=[], current_output="out")
    assert j.signal is None


def test_judge_step_none_on_invalid_signal():
    client = _FakeClient(_ok('{"signal": "sideways"}'))
    j = judge_step(client, WPM_MODEL, system="", history=[], current_output="out")
    assert j.signal is None


# ---------------------------------------------------------------- judge_trajectory


def test_judge_trajectory_uses_context_and_output():
    client = _FakeClient(_ok('{"signal": "progressed"}'))
    traj = _trajectory(query_id="p1", context="task context here", output="step output here")
    j = judge_trajectory(client, WPM_MODEL, traj)
    assert j.signal is ProgressSignal.PROGRESSED
    _, messages = client.calls[0]
    payload = messages[1]["content"]
    assert "task context here" in payload
    assert "step output here" in payload


# ---------------------------------------------------------------- judge_trajectories


def test_judge_trajectories_writes_and_counts(tmp_path: Path):
    progress = tmp_path / "progress.jsonl"
    client = _FakeClient(
        _ok('{"signal": "progressed"}'),
        _ok('{"signal": "stalled"}'),
        _ok('{"signal": null}'),
    )
    trajs = [_trajectory("p1"), _trajectory("p2"), _trajectory("p3")]
    summary = judge_trajectories(trajs, client, model_id=WPM_MODEL, progress_path=progress, resume=False)

    assert isinstance(summary, ProgressSummary)
    assert summary.trajectories == 3
    assert summary.judged == 3
    assert summary.progressed == 1
    assert summary.stalled == 1
    assert summary.regressed == 0
    assert summary.unjudgeable == 1

    # 落盘是一行一条合法 JSON，signal 为 null 时写 null。
    lines = progress.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert [r["query_id"] for r in records] == ["p1", "p2", "p3"]
    assert records[0]["signal"] == "progressed"
    assert records[2]["signal"] is None


def test_judge_trajectories_resume_skips_existing(tmp_path: Path):
    progress = tmp_path / "progress.jsonl"
    client = _FakeClient(_ok('{"signal": "progressed"}'))
    first = judge_trajectories([_trajectory("p1")], client, model_id=WPM_MODEL, progress_path=progress, resume=False)
    assert first.judged == 1

    # 重跑：已判过的 p1 跳过，不再调 API。
    second = judge_trajectories(
        [_trajectory("p1"), _trajectory("p2")],
        _FakeClient(_ok('{"signal": "stalled"}')),
        model_id=WPM_MODEL,
        progress_path=progress,
    )
    assert second.judged == 1
    assert second.skipped == 1
    assert second.progressed == 1
    assert second.stalled == 1
    # 只有 p2 被重新调用一次。
    assert len(client.calls) == 1


def test_judge_trajectories_limit_takes_first_n(tmp_path: Path):
    progress = tmp_path / "progress.jsonl"
    client = _FakeClient(_ok('{"signal": "progressed"}'), _ok('{"signal": "progressed"}'))
    summary = judge_trajectories(
        [_trajectory("p1"), _trajectory("p2"), _trajectory("p3")],
        client,
        model_id=WPM_MODEL,
        progress_path=progress,
        resume=False,
        limit=2,
    )
    assert summary.trajectories == 2
    assert summary.judged == 2
    assert len(client.calls) == 2


def test_load_progress_map_skips_half_written_trailing_line(tmp_path: Path):
    # 半写行读入不崩，已判记录保留 → 断点续判不失效。
    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        '{"query_id": "p1", "model_id": "m1", "signal": "progressed"}\n'
        '{"query_id": "p2", "model_id": "m1", "signa',  # 半写行
        encoding="utf-8",
    )
    latest = wpm.load_progress_map(progress)
    assert set(latest) == {("p1", "m1")}
    assert latest[("p1", "m1")]["signal"] == "progressed"
