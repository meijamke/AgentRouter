"""smoke：端侧小模型真实推理冒烟（**真实跑本地模型，不进 pytest**）。

本机 Ollama 已拉取 ``qwen3:0.6b`` 且服务在 ``http://127.0.0.1:11434`` 时，真实跑一次
device-weak/medium/strong 各绑定本地端点的 chat completion，验证 M3-①「部署骨架 + 本地
推理通路」。三台设备 M3-① 都降档到同一本地小模型（见 EDGE_DEVICE_MODELS）。

用法：``python smoke_edge_inference.py``

真实推理 vs 单测：单测（tests/test_edge_env.py）注入 fake 只验控制流；本脚本是真实
本地推理验收，输出每条设备的真实回复 + 实测延迟。
"""

from __future__ import annotations

from edge_env import EDGE_DEVICE_MODELS, EdgeModelExecutor, EdgeRemoteChannel, edge_base_url

_CTX = "用一句话回答：7 乘以 8 等于几？"


def main() -> int:
    channel = EdgeRemoteChannel(EdgeModelExecutor())
    print(f"端侧推理端点: {edge_base_url()}")
    failed = 0
    for device_id, local_model in EDGE_DEVICE_MODELS.items():
        try:
            output, latency_ms = channel.call(device_id, local_model, _CTX)
            print(f"[ok] {device_id} -> {local_model} ({latency_ms:.0f}ms): {output}")
        except Exception as exc:  # noqa: BLE001 - 冒烟脚本要如实打印每台设备失败原因
            failed += 1
            print(f"[fail] {device_id} -> {local_model}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover - 冒烟脚本入口
    raise SystemExit(main())