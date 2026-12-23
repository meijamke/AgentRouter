"""M2 RouteFM 行为观测画像 routefm.py 的单测。

覆盖验收口径（工单 M2-④）：
- cap_embed 维度 L=24（形状 (24, D)，有限且非全零）；
- 匿名输入：BehaviorObservation 只含可观测行为，不含模型名/厂商/参数量/静态 tps；
- 少样本接入路径：8 条观测 → 合法 cap_embed，且支持变长 K；
- 归一化成本：组内 min-max → [0,1]，退化情形 → 0；
- 接口兼容：画像特征维 == router.PROFILE_DIM，context(8)+profile(8)+λ(1)==router.INPUT_DIM，
  可直接喂 router.ScoreNet；
- 真实观测构造：build_observations 从 answer_table（correct + input/output_tokens）+ 记录取
  题目向量，处理时延 = tokens/tps（端侧口径，不用 latency_ms），correct=None 跳过。

单测用合成观测验纯逻辑（无 API 调用）；「真实运行」由 python -m routefm 读 runs/verdicts 完成。
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch

import config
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
    normalize_delay,
    observations_to_tensor,
    renormalize_observations,
)

from answer_table import AnswerEntry
from train import compute_delay


# ---------------------------------------------------------------- 合成观测（无 API）


def _qvec(seed: float = 0.0) -> tuple[float, ...]:
    """一条合成 8 维题目向量（不承载任何身份信息）。"""
    return tuple(0.1 * (i + 1) + seed for i in range(context_encoder.FEATURE_DIM))


def _obs(i: int = 0, *, quality: float = 1.0, delay: float = 100.0) -> BehaviorObservation:
    return BehaviorObservation(_qvec(i), quality, delay, delay_norm=float(i % 2))


def _obs_set(n: int = 8) -> list[BehaviorObservation]:
    return [_obs(i, quality=float(i % 2), delay=100.0 + 10.0 * i) for i in range(n)]


# ---------------------------------------------------------------- 归一化成本


def test_normalize_delay_minmax():
    assert normalize_delay([10.0, 30.0, 20.0]) == (0.0, 1.0, 0.5)


def test_normalize_delay_degenerate_is_neutral():
    # 组内 max==min（如 8 条全同一时延）→ 无相对差异，返回全 0。
    assert normalize_delay([5.0, 5.0, 5.0]) == (0.0, 0.0, 0.0)


def test_normalize_delay_empty_returns_empty_tuple():
    # 空序列前置守卫：不崩 min()（m9）。
    assert normalize_delay([]) == ()


def test_renormalize_uses_only_subset():
    obs = [
        BehaviorObservation(_qvec(0), 1.0, 100.0, 99.9),
        BehaviorObservation(_qvec(1), 0.0, 300.0, 99.9),
        BehaviorObservation(_qvec(2), 1.0, 200.0, 99.9),
    ]
    out = renormalize_observations(obs)
    assert [o.delay_norm for o in out] == [0.0, 1.0, 0.5]
    # delay 保留真实来源（tokens/tps 处理时延），不被归一化覆盖。
    assert [o.delay for o in out] == [100.0, 300.0, 200.0]


# ---------------------------------------------------------------- 匿名输入


def test_observation_is_anonymous():
    # 观测 dataclass 只有 4 个可观测行为字段，不含模型名/厂商/参数量/静态 tps。
    names = {f.name for f in fields(BehaviorObservation)}
    assert names == {"question_vec", "quality", "delay", "delay_norm"}
    for forbidden in ("model_id", "tier", "vendor", "param_b", "input_tps", "output_tps", "api_model"):
        assert forbidden not in names


def test_observations_to_tensor_shape_and_content():
    obs = _obs_set(8)
    x = observations_to_tensor(obs)
    assert tuple(x.shape) == (8, OBS_DIM)
    for i, o in enumerate(obs):
        assert torch.allclose(x[i, : context_encoder.FEATURE_DIM], torch.tensor(o.question_vec))
        assert x[i, context_encoder.FEATURE_DIM].item() == o.quality
        assert x[i, context_encoder.FEATURE_DIM + 1].item() == o.delay_norm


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
    weak = config.MODEL_TIERS["weak"].id
    medium = config.MODEL_TIERS["medium"].id
    # token 数是任意合成值；处理时延 = tokens/tps 随 config 实测 tps 推算，期望用 compute_delay 推导。
    answer_table = {
        "p1": {
            weak: AnswerEntry(correct=True, input_tokens=550, output_tokens=100),
            medium: AnswerEntry(correct=False, input_tokens=539, output_tokens=80),
        },
        "p2": {
            weak: AnswerEntry(correct=None, input_tokens=200, output_tokens=50),    # 未判定 → 跳过
            medium: AnswerEntry(correct=True, input_tokens=1078, output_tokens=160),
        },
    }
    return answer_table, records


def test_build_observations_skips_unjudged_and_uses_real_fields():
    answer_table, records = _tiny_answer_table()
    obs = build_observations(answer_table, records)
    weak = config.MODEL_TIERS["weak"].id
    medium = config.MODEL_TIERS["medium"].id

    # weak 只有 p1（p2 correct=None 跳过）。
    assert len(obs[weak]) == 1
    o = obs[weak][0]
    assert o.quality == 1.0
    # 处理时延 = tokens/tps（端侧口径），不是 runs 实测 latency_ms。
    assert o.delay == compute_delay(answer_table["p1"][weak], config.MODEL_PROFILES[weak])
    # 题目向量来自 router-visible 上下文（与 context_encoder 一致）。
    assert o.question_vec == tuple(context_encoder.encode(records["p1"]).to_vector())

    # medium 有 p1(False) + p2(True)。
    assert len(obs[medium]) == 2
    assert [o.quality for o in obs[medium]] == [0.0, 1.0]
    assert [o.delay for o in obs[medium]] == [
        compute_delay(answer_table[pid][medium], config.MODEL_PROFILES[medium])
        for pid in ("p1", "p2")
    ]


def test_build_observations_normalizes_delay_within_model():
    answer_table, records = _tiny_answer_table()
    obs = build_observations(answer_table, records)
    weak = config.MODEL_TIERS["weak"].id
    medium = config.MODEL_TIERS["medium"].id
    # medium 组内 min-max：2.0→0.0，4.0→1.0。
    assert [o.delay_norm for o in obs[medium]] == [0.0, 1.0]
    # weak 只有一条观测 → 退化 → 0.0。
    assert [o.delay_norm for o in obs[weak]] == [0.0]


def test_build_observations_ignores_latency_ms():
    # latency_ms 是云侧实测、网络主导，不进观测（附录）；成本只由 tokens/tps 决定。
    rec = {"id": "p1", "benchmark": "qmsum", "messages": [{"role": "user", "content": "hello"}]}
    weak = config.MODEL_TIERS["weak"].id
    entry = AnswerEntry(correct=True, input_tokens=550, output_tokens=100, latency_ms=99999.0)
    answer_table = {"p1": {weak: entry}}
    obs = build_observations(answer_table, {"p1": rec})
    assert obs[weak][0].delay == compute_delay(entry, config.MODEL_PROFILES[weak])  # 只由 tokens/tps 决定，latency_ms 被忽略
    assert obs[weak][0].delay_norm == 0.0


def test_build_observations_skips_unregistered_model():
    # 画像未注册 → 无 tps 可估时延 → 跳过（不混入 latency_ms 冒充端侧时延）。
    rec = {"id": "p1", "benchmark": "qmsum", "messages": [{"role": "user", "content": "hello"}]}
    answer_table = {"p1": {"ghost-model": AnswerEntry(correct=True, input_tokens=1, output_tokens=1)}}
    obs = build_observations(answer_table, {"p1": rec})
    assert obs == {}
