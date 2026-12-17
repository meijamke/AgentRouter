"""从 question_bank 抽一个「混合 workload」的 100 子集（含 mtRAG/QMSum，可 LLM-judge）。

用途：原 100 子集（--limit 100）恰好全是 swebench（执行型、缺 Docker 判不了 correct），
导致 ④b 判 correct 全是 None。这里按 workload 分层抽一个混合子集，保证 mtRAG/QMSum
（官方 open-ended LLM judge，本地可判）占主体，供分化验证（§9：弱 vs 强 correct）。

用法：python sample_subset.py   # 生成 ~/.cache/agentrouter/subset100.json（可用 AGENTROUTER_SUBSET_PATH 覆盖）
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

from common import default_cache_path
from twinrouterbench.loader import load_question_bank

# 目标分布（共 100）：mtRAG/QMSum 占 80（判断型），其余占 20（执行型，correct=None 留后）。
DEFAULT_COUNTS = {"mtrag": 40, "qmsum": 40, "bfcl": 10, "pinchbench": 5, "swebench": 5}

# 输出路径（仓库外缓存，可被 AGENTROUTER_SUBSET_PATH 覆盖）。
SUBSET_ENV = "AGENTROUTER_SUBSET_PATH"


def default_subset_path() -> Path:
    """``subset100.json`` 默认路径：环境变量 或 ``~/.cache/agentrouter/subset100.json``。"""
    return default_cache_path(SUBSET_ENV, "subset100.json")


def sample(counts: dict[str, int] | None = None, seed: int = 42) -> list[dict]:
    counts = counts or DEFAULT_COUNTS
    rng = random.Random(seed)
    recs = load_question_bank()
    by_wl: dict[str, list[dict]] = {}
    for r in recs:
        by_wl.setdefault(r.get("benchmark", "?"), []).append(r)
    picked: list[dict] = []
    shortfalls: dict[str, tuple[int, int]] = {}
    for wl, n in counts.items():
        pool = by_wl.get(wl, [])
        got = min(n, len(pool))
        picked.extend(rng.sample(pool, got))
        if got < n:
            shortfalls[wl] = (n, got)
    if shortfalls:
        detail = "，".join(f"{wl} 要 {n} 实采 {got}" for wl, (n, got) in shortfalls.items())
        print(
            f"[sample_subset] 警告：以下 workload 记录不足、抽不满目标配额（{detail}），"
            f"实际抽取 {len(picked)} 条（宣称 100 实为 {len(picked)}）。",
            file=sys.stderr,
        )
    return picked


def main() -> int:
    picked = sample()
    out = default_subset_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"抽样完成：{len(picked)} 条 → {out}")
    print("workload 分布：", dict(Counter(r["benchmark"] for r in picked)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())