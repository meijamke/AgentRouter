"""probe：M3-⑧ 端侧执行能力摸底（真实跑端侧模型 + 执行验证，**不进 pytest**）。

对三档真实端侧模型（weak/medium/strong，见 :data:`real_latency.LATENCY_DEVICES`）各跑一批
「代码/工具调用类」样本（TwinRouterBench 632 执行型 swebench/bfcl/pinchbench），逐条判定
「能执行 / 不能执行 + 证据」，落一份结构化报告（JSON + Markdown）。逻辑见
:mod:`edge_exec_probe`；**真实端侧推理 + 真执行由操作者在设备上跑**，本脚本只编排。

用法：

.. code-block:: bash

    python probe_edge_execution.py --inspect                 # 只列样本批组成（不跑模型）
    python probe_edge_execution.py --template                # 只打印空报告模板
    python probe_edge_execution.py --limit 3 --out DIR       # 真跑（端侧推理 + 执行验证）

端点/模型名可用 ``AGENTROUTER_LATENCY_BASE_URL_<TIER>`` / ``AGENTROUTER_LATENCY_MODEL_<TIER>``
覆盖（同 :func:`real_latency.latency_devices`）。真执行的工作目录用 ``--work-dir`` 指定
（默认 :func:`execution_agent.default_exec_work_dir`）。

诚实报告：端点不可达 / 数据未 materialize / 端侧产不出可执行形态，都如实落进报告，绝不
mock 结果；退出码非 0 表示有档位无法下结论（数据未就绪/推理失败/判定异常）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from edge_exec_probe import (
    DefaultProducer,
    build_report,
    render_report,
    run_probe,
    summarize_all,
    write_report_json,
)
from edge_env import LocalApiClient
from execution_agent import default_exec_work_dir
from ood_eval import EXECUTION_BENCHMARKS, load_execution_records
from real_latency import latency_devices

# 三档探测顺序（与 ood_eval.TIERS 一致）。
DEFAULT_TIERS: tuple[str, ...] = ("weak", "medium", "strong")

# 端侧推理超时（秒）：27B 级模型产 diff patch 较慢，放宽；执行验证本身另有其超时。
DEFAULT_INFER_TIMEOUT_S = 300.0

# 落盘目录环境变量（仓库外，不进 git）。
OUT_DIR_ENV = "AGENTROUTER_EDGE_PROBE_DIR"


def default_output_dir() -> Path:
    """报告落盘目录：``AGENTROUTER_EDGE_PROBE_DIR`` 或 ``~/.cache/agentrouter/edge-exec-probe``。"""
    override = os.environ.get(OUT_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "agentrouter" / "edge-exec-probe"


def load_records(
    samples_file: str | None,
    benchmark: str | None,
    limit: int | None,
    data_dir: str | None,
) -> list[dict[str, Any]]:
    """组装样本批：优先 ``--samples``（materialized JSONL），否则 TwinRouterBench 632 执行型。"""
    if samples_file:
        path = Path(samples_file)
        if not path.is_file():
            raise FileNotFoundError(f"缺少样本文件：{path}")
        records: list[dict[str, Any]] = []
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path} 每行必须是 JSON 对象")
                records.append(row)
    else:
        records = load_execution_records(data_dir=data_dir)

    if benchmark:
        records = [r for r in records if str(r.get("benchmark", "")) == benchmark]
    if limit is not None:
        records = records[:limit]
    return records


def _build_producer(devices: dict, timeout: float) -> DefaultProducer:
    clients = {
        tier: LocalApiClient(base_url=dev.base_url, timeout=timeout)
        for tier, dev in devices.items()
    }
    model_ids = {tier: dev.model_id for tier, dev in devices.items()}
    return DefaultProducer(clients, model_ids)


def _inspect(records: Sequence[dict[str, Any]]) -> str:
    counts: dict[str, int] = {b: 0 for b in EXECUTION_BENCHMARKS}
    for r in records:
        b = str(r.get("benchmark", ""))
        if b in counts:
            counts[b] += 1
    lines = ["=== 端侧执行能力摸底样本批 ==="]
    for b, n in counts.items():
        lines.append(f"  {b}: {n}")
    lines.append(f"  合计: {sum(counts.values())} 条")
    lines.append("说明: 端侧真实推理 + 执行验证由操作者在设备上跑（python probe_edge_execution.py）。")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python probe_edge_execution.py",
        description="M3-⑧ 端侧执行能力摸底：三档端侧模型跑代码/工具类样本，判定能/不能执行。",
    )
    parser.add_argument("--samples", default=None, help="materialized 样本 JSONL（缺省走 TwinRouterBench 632 执行型）。")
    parser.add_argument("--benchmark", default=None, choices=list(EXECUTION_BENCHMARKS), help="只跑某 workload。")
    parser.add_argument("--limit", type=int, default=None, help="样本批上限（调试用小批）。")
    parser.add_argument("--tiers", default=",".join(DEFAULT_TIERS), help="探测档位（逗号分隔，默认 weak,medium,strong）。")
    parser.add_argument("--timeout", type=float, default=DEFAULT_INFER_TIMEOUT_S, help="端侧单次推理超时秒。")
    parser.add_argument("--work-dir", default=None, help=f"真执行工作目录（默认 {default_exec_work_dir()}）。")
    parser.add_argument("--out", default=None, help="报告落盘目录（默认 ~/.cache/agentrouter/edge-exec-probe）。")
    parser.add_argument("--data-dir", default=None, help="TwinRouterBench 数据目录（默认走 twinrouterbench.paths）。")
    parser.add_argument("--inspect", action="store_true", help="只列样本批组成，不跑模型。")
    parser.add_argument("--template", action="store_true", help="只打印空报告模板，不跑模型。")
    args = parser.parse_args(argv)

    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())

    if args.template:
        empty = summarize_all([], tiers)
        print(render_report(empty, []))
        return 0

    try:
        records = load_records(args.samples, args.benchmark, args.limit, args.data_dir)
    except FileNotFoundError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1

    if args.inspect:
        print(_inspect(records))
        return 0

    devices = latency_devices()
    unknown = [t for t in tiers if t not in devices]
    if unknown:
        print(f"[fail] 未知档位：{unknown}（可选 {sorted(devices)}）", file=sys.stderr)
        return 2

    producer = _build_producer(devices, args.timeout)
    print(f"=== M3-⑧ 端侧执行能力摸底（{len(records)} 条样本 × {len(tiers)} 档）===")
    for tier in tiers:
        dev = devices[tier]
        print(f"  {tier}: {dev.model_id} @ {dev.base_url}（{dev.device_id}）")

    results = run_probe(
        records, tiers, producer, work_dir=args.work_dir or str(default_exec_work_dir())
    )
    summaries = summarize_all(results, tiers)
    report = build_report(summaries, results)

    out_dir = Path(args.out) if args.out else default_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report_json(str(out_dir / "report.json"), report)
    (out_dir / "report.md").write_text(render_report(summaries, results), encoding="utf-8")
    print(f"=== 报告已写 {out_dir / 'report.json'} / {out_dir / 'report.md'} ===")
    print(render_report(summaries, results))

    # 任一档「无法判定」（数据未就绪/推理失败/判定异常）→ 非 0，提示操作者补齐后重跑。
    undetermined = [s.tier for s in summaries.values() if s.n_total == 0 or (s.n_executable == 0 and s.n_not_executable == 0)]
    if undetermined:
        print(
            f"[fail] 以下档位无法下「能/不能执行」结论：{', '.join(undetermined)}"
            "（补齐 materialize 数据 / 端点可达后重跑）",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - 探针脚本入口
    raise SystemExit(main(sys.argv[1:]))
