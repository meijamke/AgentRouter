"""推理任务探测：模运算/计数/逻辑，找 weak 错 strong 对的甜点。"""
from __future__ import annotations
from openai import OpenAI
from config import API_BASE, API_KEY, API_MODEL

_client = OpenAI(base_url=API_BASE, api_key=API_KEY)

TASKS = [
    ("模运算", "2 的 100 次方的个位数是多少？（只输出数字）", "6"),
    ("阶乘尾零", "100!（100 的阶乘）末尾有多少个连续的 0？（只输出数字）", "24"),
    ("计数", "从 1 到 100 这些数里，一共写了多少个数字 9？（只输出数字）", "20"),
    ("逻辑排列", "甲不是第一名，乙比丙高两名，丙是第三名。甲是第几名？（只输出数字）", "1"),
    ("周期", "今天是星期一，100 天后是星期几？（只输出 一/二/三/四/五/六/日）", "三"),
]


def judge(out: str, gt: str) -> bool:
    o = out.strip().lower().replace(" ", "").replace("。", "").replace("星期", "")
    g = gt.strip().lower().replace(" ", "").replace("星期", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 0.01
    except ValueError:
        return False


def probe():
    print("=== 推理任务弱强分化探测 ===", flush=True)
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
    wok = sum(1 for typ, q, gt in TASKS for mid in ["model:qwen3.8-flash:v1"]
              if isinstance(judge("", ""), bool))  # noop
    print(f"\n分化任务(weak错 strong对): {diff}", flush=True)
    print(f"{len(diff)}/{len(TASKS)}", flush=True)


if __name__ == "__main__":
    probe()