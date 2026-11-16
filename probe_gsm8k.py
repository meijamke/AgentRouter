"""GSM8K 风格多步应用题探测：找 weak 错、strong 对的任务（弱强分化）。"""
from __future__ import annotations
import sys
from openai import OpenAI
from config import API_BASE, API_KEY, API_MODEL

_client = OpenAI(base_url=API_BASE, api_key=API_KEY)

TASKS = [
    ("多步分数", "小明 3 天看完一本书，第一天看了全书的 1/3，第二天看了剩下的一半，第三天看了 20 页。全书共多少页？（只输出数字）", "60"),
    ("多步代数", "一个数是 3 的倍数，把它加 5 后是 4 的倍数，这个数最小是多少？（只输出数字）", "3"),
    ("多步比例", "甲乙合作一项工程，甲单独做需 6 天，乙单独做需 12 天，两人合作需几天？（只输出数字）", "4"),
    ("多步年龄", "爸爸今年 40 岁，儿子 12 岁，再过几年爸爸年龄是儿子的 3 倍？（只输出数字）", "2"),
    ("多步数列", "1, 3, 6, 10, 15, ... 第 10 项是多少？（只输出数字）", "55"),
    ("多步速度", "甲乙两地相距 240 公里，A 车时速 60 公里从甲出发，B 车时速 80 公里从乙同时相向出发，几小时后相遇？（只输出数字，如除不尽保留两位小数）", "1.71"),
]


def judge(out: str, gt: str) -> bool:
    o = out.strip().lower().replace(" ", "").replace(",", "").replace("。", "")
    g = gt.strip().lower().replace(" ", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 0.05
    except ValueError:
        return False


def probe():
    print("=== GSM8K 风格多步应用题弱强分化探测 ===", flush=True)
    print(f"{'任务':22s} {'weak':>7s} {'medium':>7s} {'strong':>7s}", flush=True)
    diff_found = []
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
        print(f"{typ+': '+q[:16]:22s} {str(r['weak']):>7s} {str(r['medium']):>7s} {str(r['strong']):>7s}", flush=True)
        if r.get("weak") is False and r.get("strong") is True:
            diff_found.append((typ, q))
    print("\n=== 分化任务(weak=False 且 strong=True) ===", flush=True)
    for typ, q in diff_found:
        print(f"  ✓ [{typ}] {q}", flush=True)
    print(f"共 {len(diff_found)} 个分化任务 / {len(TASKS)} 个任务", flush=True)


if __name__ == "__main__":
    probe()