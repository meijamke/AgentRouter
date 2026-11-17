"""模型速度探测：测定三个模型的 input_tps / output_tps 作为 M1 基准。"""
from __future__ import annotations
import time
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

# 长输出 prompt（测 output_tps，decode 主导）
OUT_PROMPT = "请用英文从 1 数到 300，每个数字一行，只输出数字，不要任何解释。"
# 长输入 prompt（测 input_tps，prefill 主导，输出仅 2 token）
IN_PROMPT = ("请把下面这段话原样重复一遍后，只输出 OK 两个字。\n" +
             ("这是一段用于测量预填充速度的测试文本。" * 40))


def measure(client: OpenAI, model: str, prompt: str, n: int = 3):
    """多次采样，返回 (平均 tokens/秒, 平均 token 数, 平均时延)。"""
    latencies, tokens = [], []
    for _ in range(n):
        t0 = time.time()
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            temperature=0, timeout=180, max_tokens=400)
        latencies.append(time.time() - t0)
        tokens.append(r.usage.completion_tokens)
    avg_lat = sum(latencies) / len(latencies)
    avg_tok = sum(tokens) / len(tokens)
    return avg_tok / avg_lat if avg_lat > 0 else 0.0, avg_tok, avg_lat


def probe():
    print("=== 模型速度探测（input_tps / output_tps）===", flush=True)
    print(f"{'模型':14s} {'output_tps':>12s} {'input_tps':>12s} {'备注':>20s}", flush=True)
    results = {}
    for label, model, ep in TIERS:
        c = CLIENTS[ep]
        try:
            out_tps, out_tok, out_lat = measure(c, model, OUT_PROMPT)
            # input_tps：长输入 + 短输出，总时延 ≈ prefill；input_tps = prompt_tokens / 时延
            t0 = time.time()
            r = c.chat.completions.create(
                model=model, messages=[{"role": "user", "content": IN_PROMPT}],
                temperature=0, timeout=180, max_tokens=4)
            in_lat = time.time() - t0
            in_tok = r.usage.prompt_tokens
            in_tps = in_tok / in_lat if in_lat > 0 else 0.0
            results[label] = (in_tps, out_tps)
            print(f"{label:14s} {out_tps:>10.1f}t/s {in_tps:>10.1f}t/s {'out={}tok'.format(int(out_tok)):>20s}", flush=True)
        except Exception as e:
            print(f"{label:14s} ERR {type(e).__name__}: {str(e)[:60]}", flush=True)
    print("\n=== 汇总（供 config.py input_tps/output_tps）===", flush=True)
    for k, (it, ot) in results.items():
        print(f"  {k}: input_tps={it:.1f} output_tps={ot:.1f}", flush=True)


if __name__ == "__main__":
    probe()