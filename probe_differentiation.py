"""分化探测：系统测试哪类任务让 weak 错、strong 对（找弱强分化的任务）。"""
from __future__ import annotations
from openai import OpenAI
from config import API_BASE, API_KEY, API_MODEL

_client = OpenAI(base_url=API_BASE, api_key=API_KEY)

TASKS = [
    # 类型, 题目, 标准答案
    ("大数乘法", "987 × 654 = ?（只输出数字）", "645498"),
    ("大数乘法", "1234 × 5678 = ?（只输出数字）", "7006652"),
    ("大数质数", "99991 是质数吗？（只回答 是/否）", "是"),
    ("大数质数", "100003 是质数吗？（只回答 是/否）", "否"),
    ("多步链", "((37 + 58) × 12 − 45) ÷ 9 = ?（只输出数字）", "121.6666666666667"),
    ("逻辑", "小明有 3 个苹果，小红比小明多 2 个，两人共有几个苹果？（只输出数字）", "8"),
    ("代码", "写 Python 函数 fib(n) 返回斐波那契第 n 项（n=10 时返回多少？只输出数字）", "55"),
    ("代码", "写 Python：list(range(1,11)) 的第 5 个元素是什么？（只输出数字）", "5"),
]


def judge(out: str, gt: str) -> bool:
    o = out.strip().lower().replace(" ", "").replace("，", "").replace(",", "")
    g = gt.strip().lower().replace(" ", "").replace("，", "").replace(",", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 0.5
    except (ValueError, TypeError):
        return False


def probe():
    print("=== 弱强分化探测（每任务 × 三模型）===")
    print(f"{'任务':18s} {'weak':>8s} {'medium':>8s} {'strong':>8s}")
    rows = []
    for typ, q, gt in TASKS:
        r = {}
        for mid, label in [("model:qwen3.8-flash:v1", "weak"),
                           ("model:glm-5.3-flash:v1", "medium"),
                           ("model:deepseek-v4-pro:v1", "strong")]:
            try:
                resp = _client.chat.completions.create(
                    model=API_MODEL[mid], messages=[{"role": "user", "content": q}],
                    temperature=0, timeout=90)
                out = resp.choices[0].message.content.strip()
                r[label] = judge(out, gt)
            except Exception as e:
                r[label] = f"ERR:{type(e).__name__}"
        rows.append((typ, q, r))
        w, m, s = r["weak"], r["medium"], r["strong"]
        print(f"{typ+' '+q[:12]:18s} {str(w):>8s} {str(m):>8s} {str(s):>8s}")

    # 统计：哪些任务 weak=False 且 strong=True（理想分化）
    print("\n=== 分化任务（weak=False 且 strong=True）===")
    for typ, q, r in rows:
        if r.get("weak") is False and r.get("strong") is True:
            print(f"  ✓ [{typ}] {q}")


if __name__ == "__main__":
    probe()