"""M1 v7 · 真实 LLM API 执行（支持多 endpoint，每模型指定自己所属 endpoint）。"""
from __future__ import annotations
import time
from openai import OpenAI

from config import API_MODEL, ENDPOINTS

_clients: dict = {}


def _get_client(endpoint: str) -> OpenAI:
    if endpoint not in _clients:
        cfg = ENDPOINTS[endpoint]
        _clients[endpoint] = OpenAI(base_url=cfg["base"], api_key=cfg["key"])
    return _clients[endpoint]


def execute_model(profile_id: str, question: str, timeout: float = 120.0) -> tuple:
    """调用该画像 id 对应的 API 模型，返回 (output, latency_ms)。"""
    api_model, endpoint = API_MODEL[profile_id]
    t0 = time.time()
    r = _get_client(endpoint).chat.completions.create(
        model=api_model,
        messages=[{"role": "user", "content": question}],
        temperature=0,
        timeout=timeout,
    )
    latency_ms = (time.time() - t0) * 1000.0
    out = (r.choices[0].message.content or "").strip()
    return out, latency_ms