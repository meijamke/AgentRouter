"""router.py score 网络（轻量 MLP）的单测（纯 CPU）。"""

from __future__ import annotations

import torch

from config import MODEL_TIERS, MODEL_PROFILES, MOA_ID
from router import (
    CONTEXT_DIM,
    INPUT_DIM,
    LAMBDA_DIM,
    PROFILE_DIM,
    ScoreNet,
    adjust_lambda,
    clamp_lambda,
    count_parameters,
    profile_features,
    with_lambda,
)


def test_input_dims_and_param_budget():
    assert CONTEXT_DIM == 8
    assert PROFILE_DIM == 8
    assert LAMBDA_DIM == 1
    assert INPUT_DIM == 17  # context(8) + profile(8) + λ(1)
    model = ScoreNet()
    # 17→128→128→1：约 1.9 万参数（设计口径）。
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


def test_profile_features_composite_reads_as_ordinary_profile():
    # 复合画像当普通画像进 score 前向：8 维画像特征，合成速度归一化 + 聚合后能力占位。
    moa = MODEL_PROFILES[MOA_ID]
    feats = profile_features(moa, {})
    assert len(feats) == PROFILE_DIM
    # 合成速度（慢于 single）归一化后落在 [0,1]。
    assert 0.0 <= feats[0] <= 1.0
    assert 0.0 <= feats[1] <= 1.0
    # param_b=671（聚合者 strong 档位）→ 内存特征非 0、落在 score 训练分布 [0,1] 内。
    assert 0.0 < feats[2] <= 1.0
    # 5 个 skill 分 = 画像自带聚合后能力占位（无实时 skill_profile 时回退 profile.skills）。
    assert feats[3:8] == [moa.capability[s] for s in ("code", "tool", "retrieval", "summary", "skill")]


def test_profile_features_composite_skills_override_static():
    # 实时 skill_profile 覆盖画像自带的聚合后能力占位（与单模型同口径）。
    moa = MODEL_PROFILES[MOA_ID]
    override = {"code": 0.9, "tool": 0.8, "retrieval": 0.7, "summary": 0.6, "skill": 0.5}
    feats = profile_features(moa, override)
    assert feats[3:8] == [0.9, 0.8, 0.7, 0.6, 0.5]


def test_score_net_forward_on_composite_profile():
    # 复合画像进排序：ScoreNet 前向能吃复合画像的 8 维特征（17 维输入不变）。
    moa = MODEL_PROFILES[MOA_ID]
    ctx = [0.0] * CONTEXT_DIM
    x = torch.tensor([ctx + profile_features(moa, {}) + [1.0]], dtype=torch.float32)
    model = ScoreNet()
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert tuple(out.shape) == (1,)
    assert torch.isfinite(out).item()


# ---------------------------------------------------------------- λ 旋钮

def test_clamp_lambda_within_bounds():
    assert clamp_lambda(1.0) == 1.0
    assert clamp_lambda(0.25) == 0.25
    assert clamp_lambda(4.0) == 4.0
    assert clamp_lambda(0.0) == 0.25
    assert clamp_lambda(100.0) == 4.0


def test_adjust_lambda_steps_and_clamps():
    assert adjust_lambda(1.0, "faster") == 2.0
    assert adjust_lambda(1.0, "accurate") == 0.5
    assert adjust_lambda(3.0, "faster") == 4.0  # 上限夹紧
    assert adjust_lambda(0.3, "accurate") == 0.25  # 下限夹紧
    assert adjust_lambda(1.5, "none") == 1.5
    assert adjust_lambda(1.5, None) == 1.5
    assert adjust_lambda(1.5, "  FASTER ") == 3.0  # 容忍大小写空白（1.5×2=3）
    assert adjust_lambda(1.5, "sideways") == 1.5  # 未知偏好不变


def test_with_lambda_appends_clamped_lambda():
    vec = with_lambda([0.1] * 16, 2.0)
    assert len(vec) == INPUT_DIM
    assert vec[:-1] == [0.1] * 16
    assert vec[-1] == 2.0
    assert with_lambda([0.1] * 16, 999.0)[-1] == 4.0  # λ 夹紧后拼入


def test_deterministic_scores_after_manual_seed():
    torch.manual_seed(0)
    m1 = ScoreNet()
    x = torch.randn(1, INPUT_DIM)
    a = m1(x).item()
    torch.manual_seed(0)
    m2 = ScoreNet()
    b = m2(x).item()
    assert a == b