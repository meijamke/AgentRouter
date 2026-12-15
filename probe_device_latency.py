"""probe：M3-⑤ 真机延迟测量冒烟（**真实跑本地推理 + 星闪组网控制流，不进 pytest**）。

两部分：

1. **本地推理延迟**：对三档真实端侧模型（:data:`real_latency.LATENCY_DEVICES`）各跑
   ``--rounds`` 轮两阶段吞吐测量（输入阶段 ``max_tokens=1``、输出阶段 ``max_tokens=K``），
   取中位数/均值，汇总成回填 payload；
2. **星闪传输延迟**：在 mock 星闪介质上 jiuwen↔synco 做 ping/echo 测 RTT（历史滑动平均）；
   真射频由操作者在真机上测（本脚本只验组网控制流，mock 介质 RTT≈0）。

用法：``python probe_device_latency.py [--rounds 5] [--rtt-rounds 20] [--out path]``

真实端侧推理需要各端点可达（默认见 ``LATENCY_DEVICES``；可用
``AGENTROUTER_LATENCY_BASE_URL_<TIER>`` / ``AGENTROUTER_LATENCY_MODEL_<TIER>`` 覆盖）；端点
不可达时本脚本如实打印失败、继续跑 RTT，最终退出码非 0（诚实报告，不 mock 结果）。
"""

from __future__ import annotations

import argparse
import sys

from real_latency import (
    DEFAULT_ROUNDS,
    DEFAULT_RTT_ROUNDS,
    LatencyMeasurementError,
    LocalLatencySampler,
    RttSummary,
    SlidingRttWindow,
    build_backfill_payload,
    build_rtt_measurer,
    build_rtt_responder,
    default_backfill_path,
    default_client_factory,
    aggregate_tps_by_tier,
    latency_devices,
    render_config_snippet,
    summarize_rtt,
    write_backfill_json,
)
from mesh_env import SparkLinkMedium

# 星闪 RTT 测量的一对设备：jiuwen（strong 所在）↔ synco（medium/weak 所在）。
RTT_INITIATOR = "jiuwen"
RTT_RESPONDER = "synco"


def _measure_inference(rounds: int) -> tuple[dict, int]:
    devices = latency_devices()
    sampler = LocalLatencySampler(default_client_factory, rounds=rounds)
    samples_by_tier: dict = {}
    failed = 0
    print(f"=== 本地推理延迟（每档 {rounds} 轮，输入/输出 token/s）===")
    for tier, device in devices.items():
        try:
            samples = sampler.sample_tier(device)
        except LatencyMeasurementError as exc:
            failed += 1
            print(f"[fail] {tier} ({device.model_id}@{device.base_url}): {exc}")
            continue
        summary = aggregate_tps_by_tier({tier: samples})[tier]
        samples_by_tier[tier] = samples
        print(
            f"[ok] {tier} -> {summary.profile_id}: "
            f"input_tps 中位 {summary.input_tps_median:.1f} / 均值 {summary.input_tps_mean:.1f} | "
            f"output_tps 中位 {summary.output_tps_median:.1f} / 均值 {summary.output_tps_mean:.1f} "
            f"(n={summary.n_samples})"
        )
    return aggregate_tps_by_tier(samples_by_tier), failed


def _measure_rtt(rounds: int) -> dict[str, RttSummary]:
    medium = SparkLinkMedium()
    build_rtt_responder(RTT_RESPONDER, medium)
    measurer = build_rtt_measurer(RTT_INITIATOR, medium)
    measurer.discover()

    window = SlidingRttWindow()
    print(f"=== 星闪传输延迟（{RTT_INITIATOR}↔{RTT_RESPONDER}，{rounds} 轮 RTT + 滑窗平均）===")
    for _ in range(rounds):
        rtt_ms = measurer.ping_once(RTT_RESPONDER)
        window.add(rtt_ms)
    print(
        f"[ok] RTT 滑窗均值 {window.mean():.3f}ms / 中位 {window.median():.3f}ms / "
        f"最新 {window.latest():.3f}ms (n={window.count})"
    )
    print("说明: 星闪 RTT 走 M3-② 组网控制流（mock 介质 RTT≈0）；真射频测速留操作者。")

    samples = measurer.measure(RTT_RESPONDER, rounds=rounds)
    return {f"{RTT_INITIATOR}-{RTT_RESPONDER}": summarize_rtt(samples)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3-⑤ 真机延迟测量（本地推理 + 星闪 RTT + 回填）")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="本地推理每档采样轮数")
    parser.add_argument("--rtt-rounds", type=int, default=DEFAULT_RTT_ROUNDS, help="星闪 RTT 测回数")
    parser.add_argument("--out", type=str, default=None, help="回填 JSON 落盘路径（默认 ~/.cache）")
    args = parser.parse_args(argv)

    tps_summaries, failed = _measure_inference(args.rounds)
    rtt_summaries = _measure_rtt(args.rtt_rounds)

    if tps_summaries or rtt_summaries:
        payload = build_backfill_payload(tps_summaries, rtt_summaries)
        out_path = args.out or str(default_backfill_path())
        write_backfill_json(out_path, payload)
        print(f"=== 回填 payload 已写 {out_path} ===")
        print(render_config_snippet(payload))

    if failed:
        print(f"[fail] {failed} 档本地推理测量失败（端点不可达/模型未拉取），请操作者在设备上重跑")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - 探针脚本入口
    raise SystemExit(main(sys.argv[1:]))
