"""TwinRouterBench 数据加载器。

读取已下载的数据（静态 question_bank + 动态 case 清单），提供：

- 按 workload 读取每条记录，取 router-visible ``prefix``（messages）与
  ``gold tier``（target_tier / target_tier_id）；
- 各 workload 行数统计，5 个 workload prefix 加总 = 970；
- 动态 100 SWE-bench case 清单（18 astropy + 82 django）。

数据目录解析同 :mod:`twinrouterbench.paths`；数据缺失时抛出带提示的
``FileNotFoundError``（先运行 ``python -m twinrouterbench`` 下载数据）。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from .paths import WORKLOADS, WORKLOAD_DISPLAY, dynamic_ids_path, question_bank_path

_MISSING_HINT = "请先运行 python -m twinrouterbench 下载数据。"


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据文件：{path}。{_MISSING_HINT}")
    return path


def _check_workload(workload: str) -> None:
    if workload not in WORKLOADS:
        raise ValueError(f"未知 workload：{workload!r}；可选 {WORKLOADS}")


def iter_question_bank(
    benchmark: str | None = None,
    data_dir: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """逐条产出静态 question_bank 的记录（原始 dict，保留全部字段）。

    ``benchmark`` 非 None 时只产出该 workload 的记录（如 ``"swebench"``）。
    """
    if benchmark is not None:
        _check_workload(benchmark)
    path = _require(question_bank_path(data_dir))
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if benchmark is not None and row.get("benchmark") != benchmark:
                continue
            yield row


def load_question_bank(
    benchmark: str | None = None,
    data_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """返回静态 question_bank 全部记录（或按 workload 过滤后）。"""
    return list(iter_question_bank(benchmark=benchmark, data_dir=data_dir))


def records_by_workload(
    workload: str,
    data_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """返回指定 workload 的全部记录（按小写键名，如 ``"bfcl"``）。"""
    return load_question_bank(benchmark=workload, data_dir=data_dir)


def list_workloads(data_dir: Path | str | None = None) -> dict[str, int]:
    """各 workload 前缀条数：{小写键名: 条数}，5 个 workload 全部列出。"""
    counts: Counter[str] = Counter(
        row["benchmark"] for row in iter_question_bank(data_dir=data_dir)
    )
    return {w: counts.get(w, 0) for w in WORKLOADS}


def total_prefix_count(data_dir: Path | str | None = None) -> int:
    """各 workload prefix 条数加总（验收口径应等于 970）。"""
    return sum(list_workloads(data_dir=data_dir).values())


def get_prefix(record: dict[str, Any]) -> list[dict[str, Any]]:
    """取 router-visible 对话前缀（``messages`` 字段，list of {role, content}）。"""
    return record["messages"]


def get_gold_tier(record: dict[str, Any]) -> tuple[str, int]:
    """取 gold tier 标签与数值 id：``(target_tier, target_tier_id)``。

    tier 取值：low/mid/mid_high/high，对应 id 0/1/2/3。
    """
    return record["target_tier"], record["target_tier_id"]


def load_dynamic_case_ids(data_dir: Path | str | None = None) -> list[str]:
    """返回动态 100 个 SWE-bench case 的 instance_id 列表（顺序同上游清单）。"""
    path = _require(dynamic_ids_path(data_dir))
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def list_dynamic_cases(data_dir: Path | str | None = None) -> dict[str, list[str]]:
    """动态 case 按仓库分组：``{"astropy": [...], "django": [...]}``。"""
    grouped: dict[str, list[str]] = {}
    for cid in load_dynamic_case_ids(data_dir=data_dir):
        repo = cid.split("__", 1)[0]
        grouped.setdefault(repo, []).append(cid)
    return grouped


def workload_display_name(workload: str) -> str:
    """小写键名 → 展示名（如 ``"swebench"`` → ``"SWE-bench"``）。"""
    _check_workload(workload)
    return WORKLOAD_DISPLAY[workload]