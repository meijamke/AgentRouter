"""materialize_pinchbench（M3-⑧c skill GT loader）单测：fake skill checkout + fake 评分。

覆盖：
- ``parse_frontmatter``：真实 PinchBench 任务文件前导块（标量键、引号值、嵌套 YAML
  跳过、无前导块、缺 grading_type）；
- ``PinchbenchMaterializer.fields_for / materialize``：合并 grade_score+grading_type、
  保留原始字段、缺任务/缺 grading_type/缺评分/缺 instance_id 抛对应异常，绝不伪造；
- ``load_grade_scores``：合法/缺文件/非 JSON/非对象各口径；
- ``load_pinchbench_fields``：M3-⑧a loader 签名（多 instance_id → 字段 dict）；
- ``materialize_pinchbench_records``：批量逐条隔离 + 失败明细；
- ``write_jsonl``：JSONL 落盘可解析、字段保留；
- env 注入：``AGENTROUTER_PINCHBENCH_SKILL_DIR`` / ``AGENTROUTER_PINCHBENCH_GRADE_SCORES``。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import materialize_exec
from materialize_pinchbench import (
    GRADE_SCORES_ENV,
    SKILL_DIR_ENV,
    PinchbenchDependencyMissing,
    PinchbenchGradeScoreMissing,
    PinchbenchGradingTypeMissing,
    PinchbenchMaterializer,
    PinchbenchTaskMissing,
    default_grade_scores_path,
    default_skill_dir,
    load_grade_scores,
    load_pinchbench_fields,
    materialize_pinchbench_records,
    parse_frontmatter,
    write_jsonl,
)

# ---------------------------------------------------------------- 工具

_TASK_FILE = (
    "---\n"
    "id: task_01_calendar\n"
    'name: "Calendar Task"\n'  # 引号值：验证 _unquote
    "category: coding\n"
    "grading_type: automated\n"
    "timeout_seconds: 180\n"
    "workspace_files: []\n"
    "---\n"
    "## Prompt\n\nDo the task.\n"
)


def _record(iid: str, **extra) -> dict:
    record = {
        "id": f"pinchbench_{iid}_step_1",
        "instance_id": iid,
        "benchmark": "pinchbench",
        "messages": [{"role": "user", "content": "do it"}],
        "target_tier": "low",
        "target_tier_id": 0,
    }
    record.update(extra)
    return record


def _make_skill_dir(tmp_path: Path, files: dict[str, str]) -> Path:
    """造一个含 ``tasks/`` 的临时 skill 目录。"""
    tasks = tmp_path / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (tasks / name).write_text(text, encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------- parse_frontmatter

def test_parse_frontmatter_extracts_scalar_keys():
    fm = parse_frontmatter(_TASK_FILE)
    assert fm["id"] == "task_01_calendar"
    assert fm["grading_type"] == "automated"
    assert fm["name"] == "Calendar Task"  # 引号被去掉
    assert fm["category"] == "coding"
    assert "workspace_files" not in fm  # [] 值非标量，跳过（无需）


def test_parse_frontmatter_skips_nested_yaml():
    text = (
        "---\n"
        "id: task_x\n"
        "grading_type: llm_judge\n"
        "grading_weights:\n"
        "  correctness: 0.5\n"
        "  rubric_followed: 0.5\n"
        "---\n"
        "## Prompt\n\nx\n"
    )
    fm = parse_frontmatter(text)
    assert fm == {"id": "task_x", "grading_type": "llm_judge"}


def test_parse_frontmatter_no_frontmatter():
    assert parse_frontmatter("## Prompt\n\njust prose\n") == {}
    assert parse_frontmatter("") == {}


def test_parse_frontmatter_strips_inline_comment():
    # TASK_TEMPLATE.md 里 grading_type 带行内注释：剥掉 " # ..." 后得干净值。
    text = "---\nid: task_x\ngrading_type: automated # automated | llm_judge | hybrid\n---\n## Prompt\n\nx\n"
    fm = parse_frontmatter(text)
    assert fm["grading_type"] == "automated"


# ---------------------------------------------------------------- materializer

def test_fields_for_and_materialize_merge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    skill = _make_skill_dir(tmp_path, {"task_01_calendar.md": _TASK_FILE})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"task_01_calendar": 0.9})

    assert mat.fields_for("task_01_calendar") == {
        "grade_score": 0.9,
        "grading_type": "automated",
    }

    merged = mat.materialize(_record("task_01_calendar"))
    assert merged["id"] == "pinchbench_task_01_calendar_step_1"  # 原始字段保留
    assert merged["messages"] == [{"role": "user", "content": "do it"}]
    assert merged["target_tier"] == "low"
    assert merged["grade_score"] == 0.9
    assert merged["grading_type"] == "automated"


def test_materialize_missing_task(tmp_path: Path):
    skill = _make_skill_dir(tmp_path, {"task_99.md": _TASK_FILE})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"task_99": 0.9})
    with pytest.raises(PinchbenchTaskMissing, match="task_01_calendar"):
        mat.materialize(_record("task_01_calendar"))


def test_materialize_missing_skill_dir(tmp_path: Path):
    mat = PinchbenchMaterializer(skill_dir=tmp_path / "nope", grade_scores={"x": 0.9})
    with pytest.raises(PinchbenchDependencyMissing, match="tasks"):
        mat.materialize(_record("x"))


def test_materialize_missing_grading_type(tmp_path: Path):
    text = "---\nid: task_x\nname: X\n---\n## Prompt\n\nx\n"
    skill = _make_skill_dir(tmp_path, {"task_x.md": text})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"task_x": 0.9})
    with pytest.raises(PinchbenchGradingTypeMissing, match="grading_type"):
        mat.materialize(_record("task_x"))


def test_materialize_unknown_grading_type(tmp_path: Path):
    text = "---\nid: task_x\ngrading_type: magic\n---\n## Prompt\n\nx\n"
    skill = _make_skill_dir(tmp_path, {"task_x.md": text})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"task_x": 0.9})
    with pytest.raises(PinchbenchGradingTypeMissing, match="magic"):
        mat.materialize(_record("task_x"))


def test_materialize_missing_grade_score(tmp_path: Path):
    skill = _make_skill_dir(tmp_path, {"task_x.md": _TASK_FILE.replace("task_01_calendar", "task_x")})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"other": 0.9})
    with pytest.raises(PinchbenchGradeScoreMissing, match="task_x"):
        mat.materialize(_record("task_x"))


def test_materialize_missing_instance_id(tmp_path: Path):
    skill = _make_skill_dir(tmp_path, {"task_x.md": _TASK_FILE})
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"task_x": 0.9})
    with pytest.raises(PinchbenchTaskMissing, match="instance_id"):
        mat.materialize({"id": "no_iid"})


# ---------------------------------------------------------------- load_grade_scores

def test_load_grade_scores_valid(tmp_path: Path):
    p = tmp_path / "scores.json"
    p.write_text(json.dumps({"a": 0.9, "b": 0.5}), encoding="utf-8")
    assert load_grade_scores(p) == {"a": 0.9, "b": 0.5}


def test_load_grade_scores_missing_file(tmp_path: Path):
    with pytest.raises(PinchbenchGradeScoreMissing, match="参考评分"):
        load_grade_scores(tmp_path / "nope.json")


def test_load_grade_scores_malformed(tmp_path: Path):
    p = tmp_path / "scores.json"
    p.write_text("not json", encoding="utf-8")
    with pytest.raises(PinchbenchGradeScoreMissing, match="JSON"):
        load_grade_scores(p)


def test_load_grade_scores_non_object(tmp_path: Path):
    p = tmp_path / "scores.json"
    p.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(PinchbenchGradeScoreMissing, match="对象"):
        load_grade_scores(p)


# ---------------------------------------------------------------- load_pinchbench_fields（⑧a 签名）

def test_load_pinchbench_fields_multiple(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    skill = _make_skill_dir(
        tmp_path,
        {
            "t1.md": "---\nid: t1\ngrading_type: automated\n---\n## Prompt\n\nx\n",
            "t2.md": "---\nid: t2\ngrading_type: llm_judge\n---\n## Prompt\n\ny\n",
        },
    )
    fields = load_pinchbench_fields(
        ["t1", "t2"], opts={"skill_dir": skill, "grade_scores": {"t1": 0.9, "t2": 0.7}}
    )
    assert fields == {
        "t1": {"grade_score": 0.9, "grading_type": "automated"},
        "t2": {"grade_score": 0.7, "grading_type": "llm_judge"},
    }


# ---------------------------------------------------------------- 批量 + 落盘

def test_materialize_records_isolates_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    skill = _make_skill_dir(
        tmp_path,
        {
            "ok.md": "---\nid: ok\ngrading_type: hybrid\n---\n## Prompt\n\nx\n",
        },
    )
    mat = PinchbenchMaterializer(skill_dir=skill, grade_scores={"ok": 0.8})
    report = materialize_pinchbench_records([_record("ok"), _record("missing")], mat)

    assert report.total == 2
    assert len(report.ok) == 1 and report.ok[0]["instance_id"] == "ok"
    assert len(report.failed) == 1
    assert report.failed[0]["instance_id"] == "missing"
    assert report.failed[0]["record_id"] == "pinchbench_missing_step_1"
    assert "task_missing" in report.failed[0]["error"].lower() or "missing" in report.failed[0]["error"]


def test_write_jsonl_roundtrip(tmp_path: Path):
    out = tmp_path / "p.jsonl"
    rows = [_record("a"), _record("b")]
    for r in rows:
        r["grade_score"] = 0.9
        r["grading_type"] = "automated"
    write_jsonl(out, rows)

    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["instance_id"] == "a"
    assert lines[1]["grade_score"] == 0.9
    assert "messages" in lines[0]  # 原始字段保留


# ---------------------------------------------------------------- env 注入 + ⑧a 集成

def test_env_injection_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv(SKILL_DIR_ENV, raising=False)
    monkeypatch.delenv(GRADE_SCORES_ENV, raising=False)
    assert default_skill_dir().name == "pinchbench-skill"
    assert default_grade_scores_path().name == "pinchbench-grade-scores.json"

    monkeypatch.setenv(SKILL_DIR_ENV, str(tmp_path / "sk"))
    monkeypatch.setenv(GRADE_SCORES_ENV, str(tmp_path / "gs.json"))
    assert default_skill_dir() == tmp_path / "sk"
    assert default_grade_scores_path() == tmp_path / "gs.json"


def test_materialize_exec_registers_pinchbench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    skill = _make_skill_dir(tmp_path, {"t.md": "---\nid: t\ngrading_type: automated\n---\n## Prompt\n\nx\n"})
    fields = materialize_exec.materialize_fields(
        "pinchbench", ["t"], opts={"skill_dir": skill, "grade_scores": {"t": 0.95}}
    )
    assert fields == {"t": {"grade_score": 0.95, "grading_type": "automated"}}