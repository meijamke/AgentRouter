"""M1 v7 · 真实 LLM API 执行。"""
from __future__ import annotations
import time
from openai import OpenAI

from config import API_BASE, API_KEY, API_MODEL

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(base_url=API_BASE, api_key=API_KEY)
    return _client


def execute_model(profile_id: str, question: str, timeout: float = 60.0) -> tuple:
    """调用该画像 id 对应的 API 模型，返回 (output, latency_ms)。"""
    api_model = API_MODEL[profile_id]
    t0 = time.time()
    r = _get_client().chat.completions.create(
        model=api_model,
        messages=[{"role": "user", "content": question}],
        temperature=0,
        timeout=timeout,
    )
    latency_ms = (time.time() - t0) * 1000.0
    out = (r.choices[0].message.content or "").strip()
    return out, latency_ms