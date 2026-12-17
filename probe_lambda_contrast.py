"""probe_lambda_contrast.py — M3.5-④ 真数据对照：两种 λ 下复合画像路由输出。

用 TwinRouterBench 离线答案表（runs.jsonl + verdicts.jsonl + question_bank）真实数据：
1. 用 train_lambda_conditioned_score_net 训 λ 条件化 score 网络（复用 3 单模型数据，不训复合画像）；
2. 用 routing_eval.rank_models_with_composite 在 λ=质量优先/延迟优先 下路由；
3. 报告：复合画像质量优先 top-1 率 / 延迟优先回落率 + 单模型 NDCG@λ=1.0 基线。

纯离线，不碰真实 API。仅供 operator 验收复核，不纳入 pytest。
"""

from __future__ import annotations

import config
import routing_eval
import skill_eval
import train
from router import LAMBDA_QUALITY, LAMBDA_LATENCY


def main() -> None:
    answer_table = train.load_answer_table()
    if not answer_table:
        print("answer_table 为空：请先跑 M1 ④a④b 产出 runs/verdicts 后再做 λ 对照（m22 空数据守卫）。")
        return
    records = train.load_records()
    benchmark_of = {p: records[p].get("benchmark", "") for p in records if p in answer_table}
    skill_profile = skill_eval.build_skill_profile(answer_table, benchmark_of)
    strong_id = config.MODEL_TIERS["strong"].id

    model = train.train_lambda_conditioned_score_net(
        answer_table, records, skill_profile, epochs=60, lr=0.05, seed=0
    )

    # 单模型基线 NDCG@λ=1.0（λ 条件化不牺牲原排序质量）。
    base_qs = train.build_queries(answer_table, records, skill_profile, lam=1.0)
    if not base_qs:
        print("没有含 correct 非 None 候选的 prefix，无法做 λ 对照（请先产出 verdicts）。")
        return
    orders = [train.predict_order(model, q) for q in base_qs]
    ndcg1 = sum(train.ndcg(o, q.values) for o, q in zip(orders, base_qs)) / len(base_qs)

    # 单模型 strong 排第一率（验证 λ 条件化后网络对 λ 有响应）。
    strong_top1 = {}
    for lam in (0.25, 1.0, 4.0):
        qs = train.build_queries(answer_table, records, skill_profile, lam=lam)
        os_ = [train.predict_order(model, q) for q in qs]
        strong_top1[lam] = sum(1 for o in os_ if o and o[0] == strong_id) / len(os_)

    # 复合画像对照：质量优先 top-1 率 / 延迟优先回落率 / 默认（延迟优先）回落率。
    q_top1 = l_fb = d_fb = 0
    n = 0
    for q in base_qs:  # base_qs 的 prefix 顺序稳定
        prefix_id = q.prefix_id
        record = records[prefix_id]
        q_order = routing_eval.rank_models_with_composite(
            model, record, skill_profile, lam=LAMBDA_QUALITY
        )
        l_order = routing_eval.rank_models_with_composite(
            model, record, skill_profile, lam=LAMBDA_LATENCY
        )
        d_order = routing_eval.rank_models_with_composite(model, record, skill_profile)
        if q_order[0] == config.MOA_ID:
            q_top1 += 1
        if l_order[0] != config.MOA_ID:
            l_fb += 1
        if d_order[0] != config.MOA_ID:
            d_fb += 1
        n += 1

    print(f"单模型 NDCG@λ=1.0         : {ndcg1:.4f}")
    print(f"单模型 strong_top1 λ=0.25 : {strong_top1[0.25]:.3f}")
    print(f"单模型 strong_top1 λ=1.0  : {strong_top1[1.0]:.3f}")
    print(f"单模型 strong_top1 λ=4.0  : {strong_top1[4.0]:.3f}")
    print(f"复合 质量优先(λ=0.25) top-1 : {q_top1}/{n} = {q_top1/n:.3f}")
    print(f"复合 延迟优先(λ=4.0)  回落  : {l_fb}/{n} = {l_fb/n:.3f}")
    print(f"复合 默认(延迟优先)    回落  : {d_fb}/{n} = {d_fb/n:.3f}")


if __name__ == "__main__":
    main()