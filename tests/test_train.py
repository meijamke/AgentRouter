"""train.py 训练与评测逻辑的单测（合成数据，纯 CPU，无网络无密钥）。"""

from __future__ import annotations

import math

import pytest
import torch

import train
from answer_table import AnswerEntry
from schema import ModelProfile
from train import (
    Query,
    build_queries,
    compute_delay,
    compute_group_values,
    listnet_loss,
    ndcg,
    previous_step_entries,
    quality_only_order,
    speed_only_order,
    split_prefixes,
    strong_first_rate,
)

WEAK = "model:qwen2.5-7b:v1"
MED = "model:qwen2.5-32b:v1"
STR = "model:deepseek-v4.1-flash:v1"
MODELS = [WEAK, MED, STR]


def _profile(input_tps: float, output_tps: float) -> ModelProfile:
    return ModelProfile(
        id="m", tier="weak", api_model="m", endpoint="e",
        input_tps=input_tps, output_tps=output_tps, param_b=1.0,
    )


def _entry(correct, it=100, ot=50) -> AnswerEntry:
    return AnswerEntry(correct=correct, input_tokens=it, output_tokens=ot)


# ---------------------------------------------------------------- V 计算


def test_compute_delay_formula():
    p = _profile(input_tps=10.0, output_tps=5.0)
    # 100/10 + 50/5 = 10 + 10 = 20
    assert compute_delay(_entry(True, it=100, ot=50), p) == 20.0


def test_compute_group_values_minmax_normalization():
    corrects = {WEAK: False, MED: True, STR: True}
    delays = {WEAK: 50.0, MED: 30.0, STR: 70.0}  # min=30, max=70
    v = compute_group_values(corrects, delays, w_q=1.0, w_d=0.5)
    # MED 最快：delay_norm=0 → 1.0；STR 最慢：delay_norm=1 → 1-0.5=0.5；WEAK 错：-0.25。
    assert v[MED] == 1.0
    assert v[STR] == 0.5
    assert v[WEAK] == -0.25


def test_compute_group_values_all_equal_delay_no_norm():
    corrects = {WEAK: True, MED: False}
    delays = {WEAK: 10.0, MED: 10.0}
    v = compute_group_values(corrects, delays, w_q=1.0, w_d=0.5)
    # 时延相同 → 归一化为 0，只由质量决定。
    assert v[WEAK] == 1.0
    assert v[MED] == 0.0


def test_compute_group_values_lambda_scales_delay_penalty():
    # λ 越大，时延惩罚越重（λ=2 让慢模型的 V 更低），软正确率可为 float。
    corrects = {WEAK: 1.0, MED: 1.0}  # 软正确率都是 1.0
    delays = {WEAK: 10.0, MED: 50.0}  # MED 最慢 → norm=1
    v1 = compute_group_values(corrects, delays, w_q=1.0, w_d=0.5, lam=1.0)
    v2 = compute_group_values(corrects, delays, w_q=1.0, w_d=0.5, lam=2.0)
    assert v1[MED] == 0.5  # 1 - 1.0*0.5*1
    assert v2[MED] == 0.0  # 1 - 2.0*0.5*1
    assert v1[WEAK] == 1.0
    assert v2[WEAK] == 1.0


def test_compute_group_values_empty_corrects_returns_empty():
    # 空组防御：不崩 min()（m9）。
    assert compute_group_values({}, {}) == {}


def test_compute_group_values_missing_delay_key_raises():
    # corrects/delays 必须同键（m9）。
    with pytest.raises(ValueError, match="delays 缺键"):
        compute_group_values({WEAK: True, MED: False}, {WEAK: 10.0})


# ---------------------------------------------------------------- ranking loss


def test_listnet_loss_rewards_correct_order():
    # scores 与 values 同序（都是 [1, 0]）→ loss 更小。
    good_scores = torch.tensor([1.0, -1.0])
    values = torch.tensor([1.0, -1.0])
    bad_scores = torch.tensor([-1.0, 1.0])
    assert listnet_loss(good_scores, values) < listnet_loss(bad_scores, values)


# ---------------------------------------------------------------- 评测


def test_ndcg_perfect_order_is_one():
    values = {WEAK: 0.0, MED: 1.0, STR: 0.5}
    assert ndcg([MED, STR, WEAK], values) == 1.0


def test_ndcg_reversed_order_below_one():
    values = {WEAK: 0.0, MED: 1.0, STR: 0.5}
    assert ndcg([WEAK, STR, MED], values) < 1.0


def test_ndcg_k_top_one():
    values = {WEAK: 0.0, MED: 1.0, STR: 0.5}
    # 只看第一位：MED 在第一位 → 完美。
    assert ndcg([MED, WEAK, STR], values, k=1) == 1.0
    # gain=2^V：V=0 也有增益 1，故非最优首位 NDCG@1 = 2^0 / 2^1 = 0.5（不是 0）。
    assert ndcg([WEAK, MED, STR], values, k=1) == 0.5


def test_ndcg_empty_values_returns_nan():
    # idcg==0（无候选/无 V）时语义无定义，返回 NaN 而非「完美分 1.0」（m11）。
    assert math.isnan(ndcg([WEAK], {}))
    assert math.isnan(ndcg([], {WEAK: 1.0}))


def test_strong_first_rate():
    assert strong_first_rate([[STR, MED, WEAK], [STR, WEAK, MED]]) == 1.0
    assert strong_first_rate([[MED, STR, WEAK], [WEAK, MED, STR]]) == 0.0
    assert strong_first_rate([[STR], [MED]]) == 0.5
    assert math.isnan(strong_first_rate([]))


# ---------------------------------------------------------------- 划分


def test_split_prefixes_disjoint_and_sizes():
    ids = [f"p{i}" for i in range(10)]
    train_ids, test_ids = split_prefixes(ids, seed=42, train_frac=0.8)
    assert len(train_ids) == 8
    assert len(test_ids) == 2
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(ids)


def test_split_prefixes_deterministic_per_seed():
    ids = [f"p{i}" for i in range(10)]
    a = split_prefixes(ids, seed=7)
    b = split_prefixes(ids, seed=7)
    assert a == b


# ---------------------------------------------------------------- 上一步对错


def test_previous_step_entries_first_step_empty():
    step_index = {("inst", 1): "inst_step_1"}
    record = {"instance_id": "inst", "step_index": 1}
    assert previous_step_entries(record, step_index, {}) == {}


def test_previous_step_entries_returns_prev_model_entries():
    step_index = {("inst", 1): "p1", ("inst", 2): "p2"}
    table = {"p1": {WEAK: _entry(True)}}
    record = {"instance_id": "inst", "step_index": 2}
    prev = previous_step_entries(record, step_index, table)
    assert prev[WEAK].correct is True


# ---------------------------------------------------------------- 数据集


def _records() -> dict[str, dict]:
    return {
        "a": {"benchmark": "qmsum", "messages": [{"role": "user", "content": "hello"}],
              "instance_id": "i", "step_index": 1, "total_steps": 1},
        "b": {"benchmark": "mtrag", "messages": [{"role": "user", "content": "world"}],
              "instance_id": "j", "step_index": 1, "total_steps": 1},
    }


def _answer_table() -> dict:
    return {
        "a": {WEAK: _entry(True), MED: _entry(True), STR: _entry(True)},
        "b": {WEAK: _entry(False), MED: _entry(None), STR: _entry(True)},
    }


def test_build_queries_skips_none_and_requires_two_candidates():
    table = _answer_table()
    queries = build_queries(table, _records(), {})
    ids = {q.prefix_id for q in queries}
    # a 有 3 个 correct 非 None；b 只有 weak/strong 2 个非 None（medium=None 跳过）。
    assert ids == {"a", "b"}
    by_id = {q.prefix_id: q for q in queries}
    assert by_id["a"].model_ids == sorted(MODELS)
    # b 跳过 medium(None)，剩下 weak/strong，按画像 id 字典序排序。
    assert by_id["b"].model_ids == sorted([WEAK, STR])


def test_build_queries_feature_dim_is_input_dim():
    table = _answer_table()
    q = build_queries(table, _records(), {})[0]
    for vec in q.features.values():
        assert len(vec) == train.INPUT_DIM


def test_quality_and_speed_only_orders():
    table = _answer_table()
    q = build_queries(table, _records(), {"x": {}})[0]
    # speed-only：处理时延估算升序（tokens/tps，随 config 实测 tps 而定，不写死某档最慢）。
    speed = speed_only_order(q)
    assert [q.delays[m] for m in speed] == sorted(q.delays.values())
    assert speed[-1] == max(q.model_ids, key=lambda m: q.delays[m])
    # quality-only：无画像时全 0，顺序稳定。
    assert len(quality_only_order(q, {})) == 3


def test_query_dataclass_shape():
    q = Query(
        prefix_id="p", benchmark="qmsum", model_ids=[WEAK, MED],
        features={WEAK: [0.0] * 17, MED: [0.0] * 17},
        delays={WEAK: 1.0, MED: 2.0}, values={WEAK: 1.0, MED: 0.0},
    )
    assert q.model_ids == [WEAK, MED]
    assert len(q.features[WEAK]) == 17


# ---------------------------------------------------------------- 候选数不统一训练（T11）

def test_train_score_net_mixed_candidate_counts_else_branch():
    # 候选数不统一（3 与 2）→ 触发 train_score_net 的「候选数不统一」else 分支（真实数据恒 3）。
    queries = build_queries(_answer_table(), _records(), {})
    sizes = {len(q.model_ids) for q in queries}
    assert sizes == {2, 3}

    model = train.train_score_net(queries, epochs=5, seed=0)
    assert isinstance(model, train.ScoreNet)