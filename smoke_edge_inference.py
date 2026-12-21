"""smoke：端侧小模型真实推理冒烟（**真实跑本地模型，不进 pytest**）。

device-weak/medium/strong 各绑定自己的端侧推理端点（per-device ``base_url + model_id``，
见 ``edge_env.EDGE_DEVICES`` / ``edge_env.edge_devices``），真实跑一次 chat completion，
验证 M3-①「部署骨架 + 本地推理通路」的 per-device 端点映射（M3-⑦a）。

用法：``python smoke_edge_inference.py``

端点/模型名可用 ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` / ``AGENTROUTER_EDGE_MODEL_<TIER>``
覆盖（真机 IP 仅作默认值）；本脚本只消费 ``edge_devices()``，不自己拼 IP。

真实推理 vs 单测：单测（tests/test_edge_env.py）注入 fake 只验控制流；本脚本是真实
本地推理验收，输出每条设备的真实回复 + 实测延迟。
"""

from __future__ import annotations

from edge_env import EdgeRemoteChannel, edge_devices

_CTX = "用一句话回答：7 乘以 8 等于几？"


def main() -> int:
    channel = EdgeRemoteChannel()  # 按设备惰性构建绑定各自端点的执行器
    failed = 0
    for device_id, device in edge_devices().items():
        print(f"端侧推理端点[{device_id}]: {device.base_url} (模型 {device.model_id})")
        try:
            output, latency_ms = channel.call(device_id, device.model_id, _CTX)
            print(f"[ok] {device_id} -> {device.model_id} ({latency_ms:.0f}ms): {output}")
        except Exception as exc:  # noqa: BLE001 - 冒烟脚本要如实打印每台设备失败原因
            failed += 1
            print(f"[fail] {device_id} -> {device.model_id}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover - 冒烟脚本入口
    raise SystemExit(main())
