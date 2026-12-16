"""JSONL 持久化共享助手（code-review M5 / S1）。

各跑分/判定管道（scoring_pipeline / evaluator / wpm / self_credit）都「边跑边
``f.write + f.flush`` 增量追加」到 ``~/.cache/agentrouter/*.jsonl``：进程写一行写到
一半被 kill 会留下一条残缺行，下次 ``load_*_map`` 读到时 ``json.loads`` 抛
``JSONDecodeError``，整文件读不进 → 断点续跑失效（违背 AGENTS.md §7）。

本模块提供唯一的逐行容错读取实现 :func:`iter_jsonl`，四模块复用，避免各自
「裸 ``json.loads(line)``」六连复制且对崩溃半写行不设防的问题。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

# 坏行（半写行 / 非法 JSON / 顶层非对象）的处理策略。
OnBadLine = Literal["skip", "raise"]


def iter_jsonl(
    path: Path | str,
    *,
    on_bad_line: OnBadLine = "skip",
) -> list[dict[str, Any]]:
    """逐行读取 JSONL，容忍半写/非法行；缺失文件视为空。

    - ``on_bad_line="skip"``（默认）：跳过解析失败的行（进程被 kill 留下的半写行），
      断点续跑不被打断；
    - ``on_bad_line="raise"``：坏行抛 :class:`ValueError`（含文件路径与行号），
      供要求文件完整性的场景（如 ood_eval 采数）使用。

    空行与纯空白行一律跳过；跳过坏行的行号最多到文件尾部，顺序读不中断。
    """
    path = Path(path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if on_bad_line == "raise":
                    raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
                continue  # 半写行 / 非法 JSON：跳过，保住其余记录
            if not isinstance(record, dict):
                if on_bad_line == "raise":
                    raise ValueError(f"{path}:{lineno} 顶层必须是 JSON 对象")
                continue
            records.append(record)
    return records