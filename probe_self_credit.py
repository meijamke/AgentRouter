"""Self-Credit 真实 API 冒烟脚本（probe_，不纳入单测）。

用手工构造的一条多步 rollout（任务上下文 + 3 步输出）真实调 judge 模型做 Self-Credit
自标注（summary + citation + 组内归一化 credit），验证多步路径端到端可用——与
``python -m self_credit``（读 trajectory_store 落盘的轨迹）互补。

用法：``python probe_self_credit.py``（真实 API，一次调用）。
"""

from __future__ import annotations

import config
from scoring_pipeline import OpenAIApiClient
from self_credit import DEFAULT_SELF_CREDIT_MODEL_ID, DEFAULT_SELF_CREDIT_TIMEOUT_S, credit_steps

# 一条「3 步解题」rollout：第 1 步复述题目（不重要），第 2 步列式（关键），
# 第 3 步算最终答案（关键）——预期 citation 指向 2、3。
_CONTEXT = "求梯形面积：上底 4 米，下底 6 米，高 5 米。"
_STEPS = [
    "题目给出梯形的上底 4 米、下底 6 米、高 5 米，要求面积。",
    "梯形面积公式 = (上底 + 下底) × 高 ÷ 2，代入得 (4 + 6) × 5 ÷ 2。",
    "(4 + 6) × 5 ÷ 2 = 10 × 5 ÷ 2 = 25，所以梯形面积是 25 平方米。",
]


def main() -> int:
    client = OpenAIApiClient(config.load_secrets(), timeout=DEFAULT_SELF_CREDIT_TIMEOUT_S)
    result = credit_steps(client, DEFAULT_SELF_CREDIT_MODEL_ID, _STEPS, context=_CONTEXT)

    if result is None:
        print("Self-Credit 判不了（API 失败 / 输出不可解析 / 模型显式放弃）→ None")
        return 1

    print("summary   :", result.summary)
    print("citations :", list(result.citations))
    print("key_steps :", list(result.key_steps))
    print("credits   :", [round(c, 4) for c in result.credits])
    print("credits 和:", round(sum(result.credits), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
