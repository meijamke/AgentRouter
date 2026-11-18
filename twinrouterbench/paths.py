"""TwinRouterBench 缓存目录与文件路径（数据落在仓库外，不进 git）。

数据目录解析顺序：
1. 环境变量 ``TWINROUTER_BENCH_DIR``（显式覆盖）；
2. 否则落到平台缓存目录 ``~/.cache/agentrouter/twinrouterbench``。
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_DIR = "TWINROUTER_BENCH_DIR"

# 静态轨道文件名（Hugging Face Amorph/TwinRouterBench 仓库根目录）。
QUESTION_BANK_NAME = "question_bank.jsonl"
# 动态轨道文件名（GitHub CommonstackAI/TwinRouterBench 的 data/dynamic/）。
DYNAMIC_IDS_NAME = "dynamic_heldout100_ids.txt"

# 5 个静态 workload（与上游 manifest.json 的 sources 一致；行内 ``benchmark``
# 字段用小写英文键名）。
WORKLOADS = ("bfcl", "mtrag", "pinchbench", "qmsum", "swebench")

# 小写键名 → 展示名（对应工单里的 SWE-bench / BFCL / mtRAG / QMSum / PinchBench）。
WORKLOAD_DISPLAY = {
    "bfcl": "BFCL",
    "mtrag": "mtRAG",
    "pinchbench": "PinchBench",
    "qmsum": "QMSum",
    "swebench": "SWE-bench",
}

# 每个 workload 的 prefix 行数加总应等于 970（验收口径）。
EXPECTED_TOTAL_PREFIX = 970
# 动态轨道应恰好 100 个 SWE-bench case（18 astropy + 82 django）。
EXPECTED_DYNAMIC_CASES = 100


def default_data_dir() -> Path:
    """返回数据缓存目录（仓库外）。

    优先用环境变量 ``TWINROUTER_BENCH_DIR``；否则用 ``~/.cache/agentrouter/twinrouterbench``。
    """
    override = os.environ.get(ENV_DATA_DIR)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "twinrouterbench"


def question_bank_path(data_dir: Path | str | None = None) -> Path:
    """静态 question_bank.jsonl 的完整路径。"""
    root = Path(data_dir) if data_dir else default_data_dir()
    return root / "static" / QUESTION_BANK_NAME


def dynamic_ids_path(data_dir: Path | str | None = None) -> Path:
    """动态 100 case 清单（dynamic_heldout100_ids.txt）的完整路径。"""
    root = Path(data_dir) if data_dir else default_data_dir()
    return root / "dynamic" / DYNAMIC_IDS_NAME