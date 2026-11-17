"""弱中强三档分化探测：weak/medium=SiliconFlow，strong=原endpoint。"""
from __future__ import annotations
from openai import OpenAI

CLIENTS = {
    "siliconflow": OpenAI(base_url="https://api.siliconflow.cn/v1",
                          api_key="REDACTED"),
    "original": OpenAI(base_url="http://113.46.219.251/v1",
                       api_key="REDACTED"),
}

TIERS = [
    ("weak",   "Qwen/Qwen3-8B",       "siliconflow"),
    ("medium", "Qwen/Qwen3-32B",      "siliconflow"),
    ("strong", "DeepSeek-V4-Pro",     "original"),
]

TASKS = [
    ("积分", "求定积分 ∫0到1 x²·ln(x) dx 的值（只输出数值，可写分数）", "-0.1111"),
    ("阶乘尾零", "100!（100 的阶乘）末尾有多少个连续的 0？（只输出数字）", "24"),
    ("多约束分钱", "甲乙丙分一笔钱，甲得总数的 2/5，乙得剩余部分的 3/4，丙得 30 元。总数是多少？（只输出数字）", "200"),
    ("大数乘法", "987 × 654 = ?（只输出数字）", "645498"),
    ("计数", "从 1 到 100 这些数里，一共写了多少个数字 9？（只输出数字）", "20"),
    ("周期", "今天是星期一，100 天后是星期几？（只输出 一/二/三/四/五/六/日）", "三"),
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


def probe():
    print("=== 弱中强三档分化探测 ===", flush=True)
    print(f"{'任务':20s} {'weak(8B)':>10s} {'medium(32B)':>12s} {'strong(671B)':>13s}", flush=True)
    diff = 0
    for typ, q, gt in TASKS:
        r = {}
        for label, model, ep in TIERS:
            try:
                resp = CLIENTS[ep].chat.completions.create(
                    model=model, messages=[{"role": "user", "content": q}],
                    temperature=0, timeout=120)
                out = resp.choices[0].message.content.strip()
                r[label] = judge(out, gt)
            except Exception as e:
                r[label] = f"ERR:{type(e).__name__}"
        print(f"{typ+' '+q[:16]:20s} {str(r['weak']):>10s} {str(r['medium']):>12s} {str(r['strong']):>13s}", flush=True)
        if r.get("weak") is False and r.get("strong") is True:
            diff += 1
    print(f"\n分化任务(weak错 strong对): {diff}/{len(TASKS)}", flush=True)


if __name__ == "__main__":
    probe()