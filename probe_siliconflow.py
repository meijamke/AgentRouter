"""弱强分化验证：三档模型跑 benchmark，统计正确率 + 分化任务占比。

判定：成功 = 答对且不超时；失败 = 答错 或 超时（timeout 45s）。
分化指标（M1 v8 §1）：弱模型正确率<0.6 且 强模型正确率≥0.9 的任务占比 ≥30%。
"""
from __future__ import annotations
from openai import OpenAI

CLIENTS = {
    "siliconflow": OpenAI(base_url="https://api.siliconflow.cn/v1",
                          api_key="REDACTED"),
    "original": OpenAI(base_url="http://113.46.219.251/v1",
                       api_key="REDACTED"),
}

TIERS = [
    ("weak",   "Qwen/Qwen3-8B",  "siliconflow"),
    ("medium", "Qwen/Qwen3-32B", "siliconflow"),
    ("strong", "DeepSeek-V4-Pro", "original"),
]

TIMEOUT = 45

TASKS = [
    # (难度, 题目, GT)
    ("easy", "37 + 25 = ?（只输出数字）", "62"),
    ("easy", "987 × 654 = ?（只输出数字）", "645498"),
    ("easy", "今天是星期一，100 天后是星期几？（只输出 一/二/三/四/五/六/日）", "三"),
    ("medium", "100!（100 的阶乘）末尾有多少个连续的 0？（只输出数字）", "24"),
    ("medium", "甲乙丙分一笔钱，甲得总数的 2/5，乙得剩余部分的 3/4，丙得 30 元。总数是多少？（只输出数字）", "200"),
    ("medium", "从 1 到 100 这些数里，一共写了多少个数字 9？（只输出数字）", "20"),
    ("medium", "2 的 100 次方的个位数是多少？（只输出数字）", "6"),
    ("hard", "求定积分 ∫0到1 x²·ln(x) dx 的值（只输出数值，可写分数）", "-0.1111"),
    ("hard", "甲乙两人同时从相距 300 公里的两地相向而行，甲时速 50 公里，乙时速 70 公里，几小时后相遇？", "2.5"),
    ("hard", "一个长方体的长宽高分别是 3、4、5，它的对角线长度是多少？（只输出数值，可含根号）", "7.071"),
    ("hard", "1000003 是质数吗？（只回答 是/否）", "否"),
    ("hard", "某商品先涨价 20% 再降价 20%，最终价格 96 元，原价是多少？（只输出数字）", "100"),
]


def judge(out: str, gt: str) -> bool:
    o = out.strip().lower().replace(" ", "").replace("。", "").replace("星期", "").replace(",", "")
    g = gt.strip().lower().replace(" ", "").replace("星期", "").replace(",", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 0.03
    except ValueError:
        from fractions import Fraction
        try:
            return abs(float(Fraction(o)) - float(Fraction(g))) < 0.03
        except Exception:
            return False


def run_one(client, model, question, gt):
    try:
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": question}],
            temperature=0, timeout=TIMEOUT, max_tokens=500)
        out = r.choices[0].message.content.strip()
        return judge(out, gt)
    except Exception:
        return False   # 超时/错误 → 判失败


def probe():
    print("=== 弱强分化验证（timeout=45s，超时判失败）===", flush=True)
    rows = []
    for diff, q, gt in TASKS:
        r = {}
        for label, model, ep in TIERS:
            r[label] = run_one(CLIENTS[ep], model, q, gt)
        rows.append((diff, q, r))
        print(f"[{diff:6s}] {q[:20]:20s} weak={str(r['weak']):>5s} medium={str(r['medium']):>5s} strong={str(r['strong']):>5s}", flush=True)

    # 统计
    n = len(rows)
    for tier in ["weak", "medium", "strong"]:
        acc = sum(1 for _, _, r in rows if r[tier]) / n
        print(f"  {tier:6s} 正确率 = {acc:.2f}", flush=True)

    # 分化任务占比：weak错 且 strong对
    diff_tasks = [(d, q) for d, q, r in rows if (not r["weak"]) and r["strong"]]
    print(f"\n分化任务(weak错且strong对): {len(diff_tasks)}/{n} = {len(diff_tasks)/n:.0%}", flush=True)
    for d, q in diff_tasks:
        print(f"  ✓ [{d}] {q}", flush=True)
    print(f"\n达标(≥30%): {'✅' if len(diff_tasks)/n >= 0.3 else '❌ 需调硬/换任务域'}", flush=True)


if __name__ == "__main__":
    probe()