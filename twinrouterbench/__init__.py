"""TwinRouterBench 数据下载与加载。

静态轨道：Hugging Face ``Amorph/TwinRouterBench`` 的 ``question_bank.jsonl``
（970 条 router-visible prefix + gold tier，覆盖 5 个 workload：
SWE-bench / BFCL / mtRAG / QMSum / PinchBench）。

动态轨道：GitHub ``CommonstackAI/TwinRouterBench`` 的
``data/dynamic/dynamic_heldout100_ids.txt``（100 SWE-bench case：
18 astropy + 82 django）。

数据落在仓库外缓存目录，不进 git。使用：

.. code-block:: bash

    python -m twinrouterbench   # 幂等下载 + SHA-256/行数校验
"""

from __future__ import annotations

import importlib

from .loader import (
    get_gold_tier,
    get_prefix,
    iter_question_bank,
    list_dynamic_cases,
    list_workloads,
    load_dynamic_case_ids,
    load_question_bank,
    records_by_workload,
    total_prefix_count,
    workload_display_name,
)
from .paths import (
    EXPECTED_DYNAMIC_CASES,
    EXPECTED_TOTAL_PREFIX,
    WORKLOADS,
    WORKLOAD_DISPLAY,
    default_data_dir,
)

# download 懒加载：避免 ``python -m twinrouterbench.download`` 时 runpy 因
# 包 __init__ 已 import 同名子模块而发出的双重导入警告。
_LAZY_DOWNLOAD = {
    "download_all": "download_all",
    "verify_file": "verify_file",
}


def __getattr__(name: str):
    if name in _LAZY_DOWNLOAD:
        module = importlib.import_module(".download", __name__)
        value = getattr(module, _LAZY_DOWNLOAD[name])
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "download_all",
    "verify_file",
    "get_gold_tier",
    "get_prefix",
    "iter_question_bank",
    "list_dynamic_cases",
    "list_workloads",
    "load_dynamic_case_ids",
    "load_question_bank",
    "records_by_workload",
    "total_prefix_count",
    "workload_display_name",
    "default_data_dir",
    "WORKLOADS",
    "WORKLOAD_DISPLAY",
    "EXPECTED_TOTAL_PREFIX",
    "EXPECTED_DYNAMIC_CASES",
]