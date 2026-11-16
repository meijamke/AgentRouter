"""硬任务探测：积分/硬代码/多约束 word problem，找 weak 错 strong 对的甜点。"""
from __future__ import annotations
from openai import OpenAI
from config import API_BASE, API_KEY, API_MODEL

_client = OpenAI(base_url=API_BASE, api_key=API_KEY)

TASKS = [
    ("积分", "求定积分 ∫0到1 x²·ln(x) dx 的值（只输出数值，可约分）", "-0.1111"),
    ("多约束分钱", "甲乙丙分一笔钱，甲得总数的 2/5，乙得剩余部分的 3/4，丙得 30 元。总数是多少？（只输出数字）", "200"),
    ("硬质数", "1000003 是质数吗？（只回答 是/否）", "否"),
    ("硬代码", "用 Python 写二分查找函数 binary_search(arr, target)，在 [1,3,5,7,9,11,13,15] 中找 7，返回它的下标（只输出数字）", "3"),
    ("硬多步", "一件商品先涨价 25%，再降价 20%，最终价格 100 元，原价多少元？（只输出数字）", "100"),
]


def judge(out: str, gt: str) -> bool:
    o = out.strip().lower().replace(" ", "").replace(",", "").replace("。", "")
    g = gt.strip().lower().replace(" ", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 0.02
    except ValueError:
        return False


def probe():
    print("=== 硬任务弱强分化探测 ===", flush=True)
    print(f"{'任务':16s} {'weak':>7s} {'medium':>7s} {'strong':>7s}", flush=True)
    diff = []
    for typ, q, gt in TASKS:
        r = {}
        for mid, label in [("model:qwen3.8-flash:v1", "weak"),
                           ("model:glm-5.3-flash:v1", "medium"),
                           ("model:deepseek-v4-pro:v1", "strong")]:
            try:
                resp = _client.chat.completions.create(
                    model=API_MODEL[mid], messages=[{"role": "user", "content": q}],
                    temperature=0, timeout=60)
                out = resp.choices[0].message.content.strip()
                r[label] = judge(out, gt)
            except Exception as e:
                r[label] = f"ERR:{type(e).__name__}"
        print(f"{typ+': '+q[:14]:16s} {str(r['weak']):>7s} {str(r['medium']):>7s} {str(r['strong']):>7s}", flush=True)
        if r.get("weak") is False and r.get("strong") is True:
            diff.append(typ)
    print("\n=== 分化任务 ===", diff, flush=True)
    print(f"{len(diff)}/{len(TASKS)} 个任务 weak错strong对", flush=True)


if __name__ == "__main__":
    probe()