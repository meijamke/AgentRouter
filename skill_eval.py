"""SkillEval per-skill 能力画像（docs/M1-详细设计.md §2、§10 工单③）。

按 benchmark 聚合 answer_table 里各模型的 ``correct``，得到 per-skill 正确率：

    skill_profile[model_id][skill] = 该模型在该 workload 上 correct=True 的占比

- 5 个 skill 与 TwinRouterBench 的 5 类 workload 对齐（§2）；
- ``correct is None`` 的样本（执行型未判定）跳过，不计入分子分母；
- 某 skill 无任何非 None 样本时，返回 0.0（无观测 → 中性下界，明确可解释）。

与 ④a④b 共用同一批 prefix 的 correct，**不额外调用 API**（§10「③④ 共用跑分」）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping

from answer_table import AnswerTable

# 5 个 skill 键名（顺序固定，供画像特征向量使用）。
SKILLS: tuple[str, ...] = ("code", "tool", "retrieval", "summary", "skill")

# benchmark（小写键名）→ skill。
BENCHMARK_SKILL: Mapping[str, str] = {
    "swebench": "code",
    "bfcl": "tool",
    "mtrag": "retrieval",
    "qmsum": "summary",
    "pinchbench": "skill",
}


def benchmark_to_skill(benchmark: str) -> str | None:
    """benchmark 小写键名 → skill；未知返回 ``None``。"""
    return BENCHMARK_SKILL.get(str(benchmark).lower())


def build_skill_profile(
    answer_table: AnswerTable,
    benchmark_of: Mapping[str, str],
) -> dict[str, dict[str, float]]:
    """由 answer_table + 每条 prefix 的 benchmark 聚合 per-skill 正确率。

    :param answer_table: ``answer_table[prefix][model_id] = AnswerEntry``；
    :param benchmark_of: ``prefix_id → benchmark``（小写键名）；
    :return: ``{model_id: {skill: correct 率}}``（skill 键见 ``SKILLS``，缺观测为 0.0）。
    """
    # skill → {model_id: [correct 布尔值...]}
    per_skill: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    for prefix_id, models in answer_table.items():
        skill = benchmark_to_skill(str(benchmark_of.get(prefix_id, "")))
        if skill is None:
            continue
        for model_id, entry in models.items():
            if entry.correct is None:
                continue  # 执行型未判定 → 跳过
            per_skill[skill][model_id].append(bool(entry.correct))

    profile: dict[str, dict[str, float]] = {}
    for skill in SKILLS:
        for model_id, corrects in per_skill[skill].items():
            profile.setdefault(model_id, {})[skill] = sum(corrects) / len(corrects)
    # 补全缺观测的 skill 为 0.0，保证每个模型画像 5 个 skill 键齐全。
    for model_id in profile:
        for skill in SKILLS:
            profile[model_id].setdefault(skill, 0.0)
    return profile
