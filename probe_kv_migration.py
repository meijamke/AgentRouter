"""probe_kv_migration.py — M3-⑥b KV 迁移测量探针（真实跑目标设备 re-prefill，不进 pytest）。

两份「KV 迁移 vs 重新 prefill」TTFT 对照：

1. 跨设备 jiuwen 27B → synco 9B；
2. 同设备 synco 0.8B → 9B。

复用 `interfaces.kv_migration` 四段骨架做对齐判定：跨模型架构强绑定项（层数/头数/隐维/
tokenizer）不兼容 → 如实标「re-prefill」基线，**不 mock 伪造 KV 降 TTFT**（诚实红线）；
「重新 prefill」TTFT 由目标设备真实本地推理实测（``max_tokens=1``，延迟由 prefill 主导）。
真实 KV 传输/反序列化/续算由 operator 真机接入（本探针只声明控制流，不 import torch）。

端点/模型名可注入：``AGENTROUTER_LATENCY_BASE_URL_<TIER>`` / ``AGENTROUTER_LATENCY_MODEL_<TIER>``
覆盖（默认 jiuwen/synco 真机 IP 仅作默认值，不硬编码 IP）。

用法：``python probe_kv_migration.py [--rounds 3]``

真实 re-prefill 测量由 operator 在设备上跑；目标端点不可达/模型未拉取时如实打印失败、
退出码非 0（诚实报告，不 mock 结果）。
"""

from __future__ import annotations

import argparse

from kv_migration_probe import DEFAULT_SCENARIOS, KVProbeRunner, render_kv_table
from real_latency import DEFAULT_ROUNDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3-⑥b KV 迁移测量探针（跨/同设备 TTFT 对照）")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="re-prefill 采样轮数（取中位数）")
    args = parser.parse_args(argv)

    rows = KVProbeRunner(rounds=args.rounds).run(DEFAULT_SCENARIOS)
    print(render_kv_table(rows))

    print()
    print("说明: 「KV 迁移」列如实反映对齐判定——跨模型架构不兼容时 KV 迁移不可行，")
    print("      未 mock 伪造降 TTFT；「重新 prefill」列为目标设备真实推理实测（max_tokens=1）。")
    print("      真实 KV 传输/反序列化/续算由 operator 在真机接入（probe 只声明控制流）。")

    failed = [r for r in rows if r.re_prefill_ttft_ms is None]
    if failed:
        print(
            f"[fail] {len(failed)} 份对照 re-prefill 测量失败（端点不可达/模型未拉取），"
            "请 operator 在真机重跑"
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - 探针脚本入口
    raise SystemExit(main())
