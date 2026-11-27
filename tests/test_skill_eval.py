"""skill_eval.py per-skill 能力画像的单测（纯 CPU，无网络）。"""

from __future__ import annotations

from answer_table import AnswerEntry
from skill_eval import BENCHMARK_SKILL, SKILLS, benchmark_to_skill, build_skill_profile


def _entry(correct: bool | None) -> AnswerEntry:
    return AnswerEntry(correct=correct, input_tokens=10, output_tokens=5)


def test_benchmark_to_skill_mapping():
    assert benchmark_to_skill("swebench") == "code"
    assert benchmark_to_skill("bfcl") == "tool"
    assert benchmark_to_skill("mtrag") == "retrieval"
    assert benchmark_to_skill("qmsum") == "summary"
    assert benchmark_to_skill("pinchbench") == "skill"
    assert benchmark_to_skill("nope") is None


def test_skills_fixed_order_and_count():
    assert SKILLS == ("code", "tool", "retrieval", "summary", "skill")
    assert len(BENCHMARK_SKILL) == 5


def test_build_skill_profile_aggregates_correct():
    table = {
        "p1": {"w": _entry(True), "s": _entry(True)},
        "p2": {"w": _entry(False), "s": _entry(True)},
        "p3": {"w": _entry(True), "s": _entry(False)},
    }
    benchmark_of = {"p1": "qmsum", "p2": "qmsum", "p3": "qmsum"}
    profile = build_skill_profile(table, benchmark_of)
    assert profile["w"]["summary"] == 2 / 3
    assert profile["s"]["summary"] == 2 / 3


def test_build_skill_profile_skips_none_correct():
    table = {
        "p1": {"w": _entry(True)},
        "p2": {"w": _entry(None)},  # 执行型未判定 → 跳过
        "p3": {"w": _entry(False)},
    }
    benchmark_of = {"p1": "mtrag", "p2": "mtrag", "p3": "mtrag"}
    profile = build_skill_profile(table, benchmark_of)
    # 只有 True/False 计入分母（2 个），未判定跳过。
    assert profile["w"]["retrieval"] == 0.5


def test_build_skill_profile_fills_missing_skills_with_zero():
    table = {"p1": {"w": _entry(True)}}
    benchmark_of = {"p1": "qmsum"}
    profile = build_skill_profile(table, benchmark_of)
    # 每个模型画像 5 个 skill 键齐全，缺观测 0.0。
    assert set(profile["w"]) == set(SKILLS)
    assert profile["w"]["summary"] == 1.0
    assert profile["w"]["code"] == 0.0


def test_build_skill_profile_separates_by_skill():
    table = {
        "p1": {"w": _entry(True), "s": _entry(True)},
        "p2": {"w": _entry(False), "s": _entry(False)},
    }
    benchmark_of = {"p1": "qmsum", "p2": "mtrag"}
    profile = build_skill_profile(table, benchmark_of)
    # qmsum→summary，mtrag→retrieval 各 1 样本。
    assert profile["w"]["summary"] == 1.0
    assert profile["w"]["retrieval"] == 0.0
    assert profile["s"]["retrieval"] == 0.0


def test_unknown_benchmark_ignored():
    table = {"p1": {"w": _entry(True)}}
    profile = build_skill_profile(table, {"p1": "unknown"})
    assert profile == {}