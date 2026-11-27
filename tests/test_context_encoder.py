"""context_encoder.py 结构化特征抽取的单测（纯 CPU，无网络）。"""

from __future__ import annotations

import context_encoder
from context_encoder import (
    FEATURE_DIM,
    MODE_MULTI,
    MODE_SINGLE,
    MODE_TOOL,
    ContextFeatures,
    encode,
    mode_of,
)


def _record(benchmark: str, text: str, step_index=1, total_steps=1) -> dict:
    return {
        "benchmark": benchmark,
        "messages": [{"role": "user", "content": text}],
        "step_index": step_index,
        "total_steps": total_steps,
    }


def test_feature_dim_is_eight():
    assert FEATURE_DIM == 8


def test_mode_mapping():
    assert mode_of("qmsum") == MODE_SINGLE
    assert mode_of("mtrag") == MODE_SINGLE
    assert mode_of("swebench") == MODE_MULTI
    assert mode_of("pinchbench") == MODE_MULTI
    assert mode_of("bfcl") == MODE_TOOL
    # 未知保守归 single。
    assert mode_of("unknown") == MODE_SINGLE


def test_encode_vector_dimension_and_order():
    f = encode(_record("qmsum", "hello world"))
    v = f.to_vector()
    assert len(v) == FEATURE_DIM
    # 字段顺序 = 向量顺序。
    assert v == [
        f.difficulty,
        f.mode_single,
        f.mode_multi,
        f.mode_tool,
        f.step_index,
        f.step_total,
        f.number_scale,
        f.prev_correct,
    ]


def test_mode_one_hot():
    single = encode(_record("qmsum", "x")).to_vector()
    assert single[1:4] == [1.0, 0.0, 0.0]
    multi = encode(_record("swebench", "x")).to_vector()
    assert multi[1:4] == [0.0, 1.0, 0.0]
    tool = encode(_record("bfcl", "x")).to_vector()
    assert tool[1:4] == [0.0, 0.0, 1.0]


def test_first_step_prev_correct_default_zero():
    # 未传 prev_correct → 第一步默认 0。
    assert encode(_record("qmsum", "x")).prev_correct == 0.0


def test_prev_correct_values():
    assert encode(_record("qmsum", "x"), prev_correct=True).prev_correct == 1.0
    assert encode(_record("qmsum", "x"), prev_correct=False).prev_correct == -1.0
    assert encode(_record("qmsum", "x"), prev_correct=None).prev_correct == 0.0


def test_difficulty_increases_with_length():
    short = encode(_record("qmsum", "hi"))
    long = encode(_record("qmsum", "x" * 50000))
    assert long.difficulty > short.difficulty
    assert 0.0 <= short.difficulty <= 1.0


def test_number_scale_counts_digits():
    prose = encode(_record("qmsum", "no numbers here at all")).number_scale
    numeric = encode(_record("qmsum", "ids 123456 7890 456712 0999.")).number_scale
    assert numeric > prose
    assert prose >= 0.0


def test_step_features():
    f = encode(_record("qmsum", "x", step_index=3, total_steps=9))
    assert f.step_index > 0.0
    assert f.step_total >= f.step_index or f.step_total >= 0.0


def test_multimodal_text_part_flattened():
    f = encode(
        {
            "benchmark": "qmsum",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "abc 123"}]}
            ],
        }
    )
    assert f.difficulty > 0.0
    assert f.number_scale > 0.0


def test_instantiates_directly():
    f = ContextFeatures(0.1, 1.0, 0.0, 0.0, 0.7, 0.7, 0.2, 0.0)
    assert len(f.to_vector()) == 8