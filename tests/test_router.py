"""router.py score 网络（轻量 MLP）的单测（纯 CPU）。"""

from __future__ import annotations

import torch

from config import MODEL_TIERS
from router import (
    CONTEXT_DIM,
    INPUT_DIM,
    PROFILE_DIM,
    ScoreNet,
    count_parameters,
    profile_features,
)


def test_input_dims_and_param_budget():
    assert CONTEXT_DIM == 8
    assert PROFILE_DIM == 8
    assert INPUT_DIM == 16
    model = ScoreNet()
    # 16→128→128→1：约 1.9 万参数（设计口径）。
    assert 18_000 <= count_parameters(model) <= 20_000


def test_forward_shape_scalar_per_row():
    model = ScoreNet()
    x = torch.randn(4, INPUT_DIM)
    out = model(x)
    assert tuple(out.shape) == (4,)


def test_forward_batch_of_one():
    model = ScoreNet()
    out = model(torch.randn(1, INPUT_DIM))
    assert tuple(out.shape) == (1,)


def test_profile_features_dim_and_range():
    weak = MODEL_TIERS["weak"]
    feats = profile_features(weak, {"code": 0.5, "tool": 0.0, "retrieval": 0.0, "summary": 0.0, "skill": 0.0})
    assert len(feats) == PROFILE_DIM
    # 归一化后 tps/param 特征落在 [0,1] 区间。
    assert 0.0 <= feats[0] <= 1.0
    assert 0.0 <= feats[1] <= 1.0
    assert 0.0 <= feats[2] <= 1.0
    # 第 4 个 skill = code，值为 0.5。
    assert feats[3] == 0.5


def test_profile_features_missing_skill_defaults_zero():
    feats = profile_features(MODEL_TIERS["strong"], {})
    assert feats[3:8] == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_deterministic_scores_after_manual_seed():
    torch.manual_seed(0)
    m1 = ScoreNet()
    x = torch.randn(1, INPUT_DIM)
    a = m1(x).item()
    torch.manual_seed(0)
    m2 = ScoreNet()
    b = m2(x).item()
    assert a == b