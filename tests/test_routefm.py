"""M2 RouteFM 行为观测画像 routefm.py 的单测。

覆盖验收口径（工单 M2-④）：
- cap_embed 维度 L=24（形状 (24, D)，有限且非全零）；
- 匿名输入：BehaviorObservation 只含可观测行为，不含模型名/厂商/参数量/静态 tps；
- 少样本接入路径：8 条观测 → 合法 cap_embed，且支持变长 K；
- 归一化延迟：组内 min-max → [0,1]，退化情形 → 0；
- 接口兼容：画像特征维 == router.PROFILE_DIM，context(8)+profile(8)+λ(1)==router.INPUT_DIM，
  可直接喂 router.ScoreNet；
- 真实观测构造：build_observations 从 answer_table（correct + latency_ms）+ 记录取题目向量，
  correct=None 跳过。

单测用合成观测验纯逻辑（无 API 调用）；「真实运行」由 python -m routefm 读 runs/verdicts 完成。
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch

import context_encoder
import router
import routefm
from routefm import (
    L_TOKEN,
    OBS_DIM,
    PROFILE_DIM,
    TOKEN_DIM,
    BehaviorObservation,
    RouteFMEncoder,
    RouteFMProfile,
    build_cap_embed,
    build_observations,
    cap_embed_is_valid,
    normalize_latency,
    observations_to_tensor,
    renormalize_observations,
)

from answer_table import AnswerEntry


# ---------------------------------------------------------------- 合成观测（无 API）


def _qvec(seed: float = 0.0) -> tuple[float, ...]:
    """一条合成 8 维题目向量（不承载任何身份信息）。"""
    return tuple(0.1 * (i + 1) + seed for i in range(context_encoder.FEATURE_DIM))


def _obs(i: int = 0, *, quality: float = 1.0, latency_ms: float = 100.0) -> BehaviorObservation:
    return BehaviorObservation(_qvec(i), quality, latency_ms, latency_norm=float(i % 2))


def _obs_set(n: int = 8) -> list[BehaviorObservation]:
    return [_obs(i, quality=float(i % 2), latency_ms=100.0 + 10.0 * i) for i in range(n)]


# ---------------------------------------------------------------- 归一化延迟


def test_normalize_latency_minmax():
    assert normalize_latency([10.0, 30.0, 20.0]) == (0.0, 1.0, 0.5)


def test_normalize_latency_degenerate_is_neutral():
    # 组内 max==min（如 8 条全同时延）→ 无相对差异，返回全 0。
    assert normalize_latency([5.0, 5.0, 5.0]) == (0.0, 0.0, 0.0)


def test_normalize_latency_empty_returns_empty_tuple():
    # 空序列前置守卫：不崩 min()（m9）。
    assert normalize_latency([]) == ()


def test_renormalize_uses_only_subset():
    obs = [
        BehaviorObservation(_qvec(0), 1.0, 100.0, 99.9),
        BehaviorObservation(_qvec(1), 0.0, 300.0, 99.9),
        BehaviorObservation(_qvec(2), 1.0, 200.0, 99.9),
    ]
    out = renormalize_observations(obs)
    assert [o.latency_norm for o in out] == [0.0, 1.0, 0.5]
    # latency_ms 保留真实来源，不被归一化覆盖。
    assert [o.latency_ms for o in out] == [100.0, 300.0, 200.0]


# ---------------------------------------------------------------- 匿名输入


def test_observation_is_anonymous():
    # 观测 dataclass 只有 4 个可观测行为字段，不含模型名/厂商/参数量/静态 tps。
    names = {f.name for f in fields(BehaviorObservation)}
    assert names == {"question_vec", "quality", "latency_ms", "latency_norm"}
    for forbidden in ("model_id", "tier", "vendor", "param_b", "input_tps", "output_tps", "api_model"):
        assert forbidden not in names


def test_observations_to_tensor_shape_and_content():
    obs = _obs_set(8)
    x = observations_to_tensor(obs)
    assert tuple(x.shape) == (8, OBS_DIM)
    for i, o in enumerate(obs):
        assert torch.allclose(x[i, : context_encoder.FEATURE_DIM], torch.tensor(o.question_vec))
        assert x[i, context_encoder.FEATURE_DIM].item() == o.quality
        assert x[i, context_encoder.FEATURE_DIM + 1].item() == o.latency_norm


def test_observations_to_tensor_rejects_empty():
    with pytest.raises(ValueError):
        observations_to_tensor([])


def test_observations_to_tensor_rejects_bad_question_dim():
    bad = BehaviorObservation((0.0, 0.0), 1.0, 100.0, 0.5)
    with pytest.raises(ValueError):
        observations_to_tensor([bad])


# ---------------------------------------------------------------- cap_embed 维度 L=24


def test_l_token_is_24():
    assert L_TOKEN == 24


def test_cap_embed_dimension_is_L24():
    cap = build_cap_embed(_obs_set(8), seed=0)
    assert tuple(cap.shape) == (L_TOKEN, TOKEN_DIM) == (24, 16)


def test_cap_embed_is_valid():
    cap = build_cap_embed(_obs_set(8), seed=0)
    assert cap_embed_is_valid(cap)
    assert bool(torch.isfinite(cap).all())
    assert bool((cap != 0).any())


def test_cap_embed_deterministic_with_seed():
    a = build_cap_embed(_obs_set(8), seed=7)
    b = build_cap_embed(_obs_set(8), seed=7)
    assert torch.allclose(a, b)


def test_cap_embed_supports_variable_k():
    # 少样本 8 条与更少/更多观测都支持（induced set attention 变长 K）。
    for k in (1, 3, 8, 30):
        cap = build_cap_embed(_obs_set(k), seed=0)
        assert tuple(cap.shape) == (L_TOKEN, TOKEN_DIM)
        assert cap_embed_is_valid(cap)


def test_encoder_is_lightweight_skeleton():
    enc = RouteFMEncoder()
    n_params = sum(p.numel() for p in enc.parameters())
    assert n_params < 20_000  # 骨架保持轻量（与 score 网络 ≈1.9 万同量级）


# ---------------------------------------------------------------- 接口兼容（score 网络消费）


def test_profile_features_dimension_matches_router():
    profile = RouteFMProfile().profile_features(_obs_set(8))
    assert len(profile) == PROFILE_DIM == router.PROFILE_DIM


def test_profile_feeds_score_net_input_dim():
    # context(8) + profile(8) + λ(1) == router.INPUT_DIM(17)，score 网络可直接消费（接口兼容）。
    assert context_encoder.FEATURE_DIM + routefm.PROFILE_DIM + router.LAMBDA_DIM == router.INPUT_DIM
    ctx = context_encoder.encode(
        {"benchmark": "qmsum", "messages": [{"role": "user", "content": "hi"}]}
    ).to_vector()
    profile = RouteFMProfile().profile_features(_obs_set(8))
    x = torch.tensor([ctx + profile + [router.LAMBDA_DEFAULT]], dtype=torch.float32)
    net = router.ScoreNet()
    net.eval()
    with torch.no_grad():
        out = net(x)
    assert tuple(out.shape) == (1,)


# ---------------------------------------------------------------- 真实观测构造


def _tiny_answer_table():
    rec_a = {"id": "p1", "benchmark": "qmsum", "messages": [{"role": "user", "content": "hello"}]}
    rec_b = {"id": "p2", "benchmark": "mtrag", "messages": [{"role": "user", "content": "query two"}]}
    records = {"p1": rec_a, "p2": rec_b}
    answer_table = {
        "p1": {
            "m1": AnswerEntry(correct=True, latency_ms=100.0),
            "m2": AnswerEntry(correct=False, latency_ms=300.0),
        },
        "p2": {
            "m1": AnswerEntry(correct=None, latency_ms=200.0),  # 未判定 → 跳过
            "m2": AnswerEntry(correct=True, latency_ms=500.0),
        },
    }
    return answer_table, records


def test_build_observations_skips_unjudged_and_uses_real_fields():
    answer_table, records = _tiny_answer_table()
    obs = build_observations(answer_table, records)

    # m1 只有 p1（p2 correct=None 跳过）。
    assert len(obs["m1"]) == 1
    o = obs["m1"][0]
    assert o.quality == 1.0
    assert o.latency_ms == 100.0
    # 题目向量来自 router-visible 上下文（与 context_encoder 一致）。
    assert o.question_vec == tuple(context_encoder.encode(records["p1"]).to_vector())

    # m2 有 p1(False,300) + p2(True,500)。
    assert len(obs["m2"]) == 2
    assert [o.quality for o in obs["m2"]] == [0.0, 1.0]
    assert [o.latency_ms for o in obs["m2"]] == [300.0, 500.0]


def test_build_observations_normalizes_latency_within_model():
    answer_table, records = _tiny_answer_table()
    obs = build_observations(answer_table, records)
    # m2 组内 min-max：300→0.0，500→1.0。
    assert [o.latency_norm for o in obs["m2"]] == [0.0, 1.0]
    # m1 只有一条观测 → 退化 → 0.0。
    assert [o.latency_norm for o in obs["m1"]] == [0.0]
