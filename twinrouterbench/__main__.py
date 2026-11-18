"""``python -m twinrouterbench`` 入口：下载并校验 TwinRouterBench 数据。"""

from __future__ import annotations

from .download import _main

if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(_main())