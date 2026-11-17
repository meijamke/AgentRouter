"""benchmark 工单① 的单测：加载与 GT 校验逻辑 + 分化统计口径。"""

from __future__ import annotations

import pytest

from benchmark import (
    DIFFICULTIES,
    MODES,
    Task,
    extract_answer,
    grade_task,
    load_tasks,
    step_accuracy,
    verify_ground_truth,
)
from benchmark.differentiation import MockModel, run_mock

# 2 模式 × 3 难度，每单元 17 道 → 102 道任务。
_EXPECTED_TOTAL = 102


@pytest.fixture(scope="module")
def tasks():
    return load_tasks()


def test_load_tasks_shape(tasks):
    """加载出 6 个单元、102 道任务，且 single=1 步 / multi=3 步。"""
    assert len(tasks) == _EXPECTED_TOTAL

    cells = {}
    for t in tasks:
        assert t.mode in MODES
        assert t.cliff in DIFFICULTIES
        cells[(t.mode, t.cliff)] = cells.get((t.mode, t.cliff), 0) + 1
        if t.mode == "single":
            assert len(t.steps) == 1
        else:
            assert len(t.steps) == 3

    # 6 个单元都齐全且任务数相等。
    assert set(cells) == {(m, d) for m in MODES for d in DIFFICULTIES}
    assert len(set(cells.values())) == 1


def test_ground_truth_script_verifiable(tasks):
    """每一道任务每个 step 的 GT 都能由参数程序化重算，无人工标注。"""
    for t in tasks:
        ok, detail = verify_ground_truth(t)
        assert ok, detail


def test_ground_truth_programmatic_spot_checks():
    """用已知程序化结果抽查若干题目类型的计算函数。"""
    # 同模块内直接验证公共计算函数的确定性。
    from benchmark.tasks import (
        _digit_sum,
        _factorial_trailing_zeros,
        compute_step_answer,
    )

    assert compute_step_answer("add_sub", (12, 7, "+")) == 19
    assert compute_step_answer("add_sub", (12, 7, "-")) == 5
    assert compute_step_answer("multiply", (23, 4)) == 92
    assert compute_step_answer("digit_sum", (12345,)) == 15
    assert _digit_sum(999999) == 54
    assert compute_step_answer("trailing_zeros", (20,)) == 4  # 20! 末位 4 个 0
    assert _factorial_trailing_zeros(100) == 24  # 100! 末位 24 个 0
    assert compute_step_answer("modular_pow", (2, 10, 7)) == 2


def test_multi_steps_form_dependency_chain(tasks):
    """multi 任务各步参数确实链式依赖：后一步携带前一步 GT 数值。"""
    for t in tasks:
        if t.mode != "multi":
            continue
        assert len(t.steps) == 3
        # 第 2 步的乘法因子等于第 1 步的 GT 结果（链式传递）。
        assert t.steps[1].parameters[0] == t.steps[0].answer
        # 第 3 步的结果依赖第 2 步的 GT。
        assert t.steps[1].answer in t.steps[2].parameters or (
            t.steps[2].kind == "digit_sum"
            and t.steps[2].parameters == (t.steps[1].answer,)
        )


def test_extract_answer_robust():
    assert extract_answer("42") == 42
    assert extract_answer("答案是 42") == 42
    assert extract_answer("计算结果为 -7") == -7
    assert extract_answer("1,234") == 1234
    assert extract_answer("最终结果：42。") == 42
    assert extract_answer("```\n999\n```") == 999
    assert extract_answer("nothing here") is None
    assert extract_answer("") is None


def test_grade_step_and_accuracy():
    """判分与准确率：抽取整数与 GT 精确比较。"""
    from benchmark.tasks import _build_step

    step = _build_step("add_sub", (12, 7, "+"), "easy", "single", 0, 100)
    task = Task(task_id="demo", mode="single", cliff="easy", steps=(step,))
    assert grade_task({0: "19"}, task) == [True]
    assert grade_task({0: "20"}, task) == [False]
    assert step_accuracy({0: "19"}, task) == 1.0
    assert step_accuracy({0: "wrong"}, task) == 0.0


def test_mock_differentiation_meets_criterion(tasks):
    """mock 弱/强模型的分化统计要达到 ≥ 30%（验证统计口径与出题分化性）。"""
    stats = run_mock(tasks)
    assert stats["total_tasks"] == _EXPECTED_TOTAL
    assert stats["diff_ratio"] >= 0.30, (
        f"mock 分化占比 {stats['diff_ratio']:.1%} < 30%，出题分化性不足"
    )
    # 各单元数据完整。
    assert set(stats["cells"]) == {
        f"{m}/{d}" for m in MODES for d in DIFFICULTIES
    }


def test_mock_model_tier_and_determinism():
    """mock 模型校验档位、且同 seed 输出确定。"""
    from benchmark.tasks import _build_step

    step = _build_step("multiply", (23, 4), "medium", "single", 0, 1000)
    a = MockModel("weak")
    b = MockModel("weak")
    assert a.answer(step).isdigit()
    assert a.answer(step) == b.answer(step)  # 同 seed 确定
    with pytest.raises(ValueError):
        MockModel("unknown")