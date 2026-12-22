"""全仓共享的零依赖小工具（code-review S3）。

采集 / 回填 / 重训 / 跑分各模块重复的几段样板：UTC 时间戳、``~/.cache/agentrouter``
默认落盘路径（``ENV 覆盖 或 仓库外缓存``）。抽出共享实现，避免跨文件复制（各模块保留
自己的 :func:`default_*_path` 薄封装，供既有 import 与 CLI 帮助文案使用）。
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path


def utc_now_iso() -> str:
    """当前 UTC 时间的 ISO 字符串（采集/落盘时间戳）。"""
    return datetime.now(timezone.utc).isoformat()


def default_cache_path(env_var: str, filename: str) -> Path:
    """``~/.cache/agentrouter/<filename>`` 默认路径，可被 ``env_var`` 覆盖（仓库外，不进 git）。"""
    override = os.environ.get(env_var)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / filename


# materialize 输出 JSONL 的统一环境变量与默认目录（materialize_exec / materialize_bfcl /
# materialize_pinchbench 三套 loader 共用，避免目录名/环境变量漂移）。
MATERIALIZE_OUT_ENV = "AGENTROUTER_MATERIALIZE_OUT"


def materialize_out_path(benchmark: str, override: str | None = None) -> Path:
    """materialize 输出 JSONL 路径（三套 loader 统一约定）。

    显式 ``override`` 或环境变量 ``AGENTROUTER_MATERIALIZE_OUT`` 存在时：带 ``.jsonl``/
    ``.json`` 后缀视为文件，否则视为目录（``<benchmark>.jsonl``，``all`` 模式下每
    benchmark 一个文件）。否则落默认缓存目录 ``~/.cache/agentrouter/materialize/``。
    """
    value = override or os.environ.get(MATERIALIZE_OUT_ENV)
    if value:
        p = Path(value).expanduser()
        if p.suffix in (".jsonl", ".json"):
            return p
        return p / f"{benchmark}.jsonl"
    return Path.home() / ".cache" / "agentrouter" / "materialize" / f"{benchmark}.jsonl"