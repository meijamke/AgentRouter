"""smoke：M3-③ 一条真实「端侧路由」冒烟（端侧推理 + 星闪直连，**真实跑，不进 pytest**）。

三台端侧设备（device-weak/medium/strong）各绑定自己的端侧推理端点（per-device
``base_url + model_id``，见 ``edge_env.edge_devices``）在共享星闪介质上组网（M3-② 组网
控制流：发现/认证/直连/交换，真射频 M3 后期接，此处控制流真实执行）：

1. 三台端侧设备在共享星闪介质上组网；
2. 本地设备 device-strong 星闪发现邻居，用三接口真机实现接线 M1 的 agent 纯逻辑；
3. router 输出画像 id 排序（弱→中→强）→ 实例选择层命中 device-weak → 星闪直连到对端
   → 对端用其本地模型**真实推理**并回传。

端点/模型名可用 ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` / ``AGENTROUTER_EDGE_MODEL_<TIER>``
覆盖（真机 IP 仅作默认值）；本脚本只消费 ``edge_devices()``，不自己拼 IP。

验收点：命中远程设备（非上云兜底）、输出是真实本地模型回复、延迟为真实端到端延迟。

用法：``python smoke_edge_route.py``

真实推理 vs 单测：单测（tests/test_real_env.py）注入 fake 只验控制流；本脚本是
真实端侧路由验收（真实本地推理 + 真实星闪组网控制流）。
"""

from __future__ import annotations

from edge_env import edge_devices
from mesh_env import SparkLinkMedium
from real_env import EDGE_DEVICE_PROFILES, build_edge_mesh, wire_edge_agent

# 本地（发起路由）的设备；星闪发现会排除自身。
LOCAL_DEVICE_ID = "device-strong"

_CTX = "用一句话回答：7 乘以 8 等于几？"


def main() -> int:
    medium = SparkLinkMedium()
    node_ids = ["device-weak", "device-medium", "device-strong"]
    nodes = build_edge_mesh(node_ids, medium)  # 真实端侧推理执行器（按设备惰性构建各自端点客户端）

    local = nodes[LOCAL_DEVICE_ID]
    local.registry.discover()
    neighbors = {s.device_id: s for s in local.registry.query()}

    # router 输出画像 id 排序（弱→中→强）：显式按档位序列列出，不依赖 EDGE_DEVICE_PROFILES 插入序。
    ranked = [EDGE_DEVICE_PROFILES[d] for d in ("device-weak", "device-medium", "device-strong")]
    _, agent = wire_edge_agent(local)

    print("端侧推理端点:")
    for device_id, device in edge_devices().items():
        print(f"  {device_id}: {device.base_url} (模型 {device.model_id})")
    print(f"星闪发现邻居: {sorted(neighbors)}")
    print(f"router 画像排序: {ranked}")

    try:
        # 用 agent.run 返回的**实际执行**选择回填，不预选打印再重选（避免错标换机/上云兜底）。
        selection, (output, latency_ms) = agent.run(ranked, _CTX)
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本如实打印失败原因
        print(f"[fail] 端侧路由失败: {exc}")
        return 1

    if selection.is_cloud:
        print("实例选择: 上云兜底（本地无候选，非端侧路由）")
        print("[fail] 未命中远程端侧设备，无法验收「端侧路由」")
        return 1

    selected_device = selection.device_id
    assert selected_device is not None
    local_model = edge_devices()[selected_device].model_id
    print(f"实例选择: {(selection.model_id, selection.device_id)}")
    print(
        f"[ok] 端侧路由: {selected_device} 经星闪直连，本地 {local_model} 真实推理"
        f"（{latency_ms:.0f}ms）: {output}"
    )
    print(
        "说明: 星闪直连走 M3-② 组网控制流（发现/认证/直连/交换）；"
        "真射频 M3 后期接，此处不造假成功。"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - 冒烟脚本入口
    raise SystemExit(main())