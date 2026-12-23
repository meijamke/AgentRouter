"""M3-③ 三接口真机实现整合（docs/M3-详细设计.md §2③、§5③）。

M3-① 端侧推理（:class:`edge_env.EdgeModelExecutor`）、M3-② 星闪组网
（:class:`mesh_env.MeshRemoteChannel` / :class:`mesh_env.MeshDeviceRegistry`）已就绪；
本模块把它们**接线**成一套可跑的真机环境，并复用 M1 的实例选择层
（:class:`agent.InstanceSelector` / :class:`agent.Agent`）纯逻辑——只换三接口实现，
fallback / 锁 / 换机 / 上云 逻辑不改。

三接口真机实现对应关系：

- ``ModelExecutor`` → :class:`edge_env.EdgeModelExecutor`（端侧本地推理，非云 API）；
- ``RemoteChannel`` → :class:`mesh_env.MeshRemoteChannel`（星闪直连，非云 API 模拟）；
- ``DeviceRegistry`` → :class:`mesh_env.MeshDeviceRegistry`（星闪发现邻居；M3-④ 才做
  真实采集，本工单先用「星闪发现的邻居 + 端侧真实可执行状态」替换 M1 静态表）。

本模块新增的**接线逻辑**（不改 edge_env / mesh_env / agent）：

- :data:`EDGE_DEVICE_PROFILES`：**router 画像 id ↔ 端侧设备** reconcile（M3-① 留的
  口子）。每台端侧设备「服务」一个 router 画像（device-weak/medium/strong 各服务
  弱/中/强档）：设备状态里 ``deployed_models`` 填该画像 id，供实例选择层按 router
  输出的画像 id 匹配；实际执行按该设备绑定的本地模型名跑（见
  :func:`edge_env.edge_devices`，per-device ``base_url + model_id``）。
- :func:`edge_device_state`：端侧设备「真实可执行状态」快照——星闪网络 + 服务的画像 +
  合理瞬态值占位（M3-④ 才换成真实心跳采集，此处不伪造达标）。
- :class:`EdgeProfileExecutor`：端侧 reconcile 执行器——把 router 画像 id 映射回该设备
  绑定的本地模型名，再交 :class:`edge_env.EdgeModelExecutor` 真实跑端侧推理。
- :func:`build_mesh_node` / :func:`build_edge_mesh` / :func:`wire_edge_agent`：把上面的
  状态/执行器装进 :class:`mesh_env.MeshNode`，并给出「本地设备三接口真机接线」。

红线（诚实报告）：端侧推理**真实跑**本地模型（各设备 per-device 端点 + 模型，见
:func:`edge_env.edge_devices`）；星闪直连走
M3-② 组网控制流（发现 / 认证 / 直连 / 请求-响应交换）。M3-② 的
:class:`mesh_env.InMemorySparkLinkRadio` 是**内存介质 mock 星闪硬件**（真射频 M3 后期
接），但发现/认证/直连/交换的控制流真实执行、不造假成功；端侧瞬态值（内存/电量/温度/
负载）是 M3-④ 前的合理占位，不是伪造达标。真实端侧路由验收见 ``smoke_edge_route.py``。
"""

from __future__ import annotations

from typing import Iterable

from agent import Agent, DiscountFn, InstanceSelector
from edge_env import EDGE_DEVICES, EdgeModelExecutor, edge_devices
from interfaces import (
    Context,
    DeviceState,
    InferenceResult,
    ModelExecutor,
    NetworkInfo,
    UnknownDeviceError,
)
from mesh_env import DEFAULT_MESH_PSK, InMemorySparkLinkRadio, MeshNode, SparkLinkMedium

# ---------------------------------------------------------------- router 画像 ↔ 端侧设备

# device_id → 其服务的 router 画像 id（弱/中/强三档 reconciles 到端侧设备）。
#
# 由 :data:`edge_env.EDGE_DEVICES` 派生（每台端侧设备的 ``profile_id``），单一数据源；
# M1 里 device-weak 部署画像 model:qwen2.5-7b:v1（device_env.DEVICE_MODELS，云 API 执行），
# M3 里 device-weak 仍「服务」同一画像，但实际由该设备的本地模型代理（edge_devices()）。
EDGE_DEVICE_PROFILES: dict[str, str] = {
    device.device_id: device.profile_id for device in EDGE_DEVICES.values()
}

# 每台端侧设备的瞬态值（合理占位，M3-④ 换成真实心跳采集；非伪造达标）。
# network_type 换星闪（M3-②）；带宽/信号为星闪近距离直连的近似值。
_DEVICE_TELEMETRY: dict[str, dict[str, float | str]] = {
    "device-weak": {
        "memory_available_gb": 4.0,
        "battery_pct": 80.0,
        "temperature_c": 40.0,
        "bandwidth_mbps": 20.0,
        "signal_strength": 0.8,
        "load": 0.4,
    },
    "device-medium": {
        "memory_available_gb": 8.0,
        "battery_pct": 72.0,
        "temperature_c": 42.0,
        "bandwidth_mbps": 20.0,
        "signal_strength": 0.9,
        "load": 0.5,
    },
    "device-strong": {
        "memory_available_gb": 16.0,
        "battery_pct": 95.0,
        "temperature_c": 45.0,
        "bandwidth_mbps": 30.0,
        "signal_strength": 0.95,
        "load": 0.4,
    },
}


def edge_device_state(device_id: str) -> DeviceState:
    """构建一台端侧设备「真实可执行状态」快照（``deployed_models`` = 其服务的画像 id）。

    M3 端侧设备 1:1 服务一个 router 画像（``EDGE_DEVICE_PROFILES``），``deployed_models``
    填画像 id 供实例选择层匹配 router 输出；网络类型为星闪；瞬态值为 M3-④ 前的合理占位。
    """
    profile_id = EDGE_DEVICE_PROFILES.get(device_id)
    if profile_id is None:
        raise UnknownDeviceError(device_id)
    tele = _DEVICE_TELEMETRY[device_id]
    return DeviceState(
        device_id=device_id,
        online=True,
        memory_available_gb=float(tele["memory_available_gb"]),
        battery_pct=float(tele["battery_pct"]),
        temperature_c=float(tele["temperature_c"]),
        network=NetworkInfo(
            "sparklink",
            float(tele["bandwidth_mbps"]),
            float(tele["signal_strength"]),
        ),
        load=float(tele["load"]),
        deployed_models=(profile_id,),
        model_busy={profile_id: False},
    )


# ---------------------------------------------------------------- 端侧 reconcile 执行器


class EdgeProfileExecutor:
    """端侧 reconcile 执行器：router 画像 id → 该设备绑定的本地模型 → 端侧真实推理。

    星闪直连请求里透传的是 router 首选画像 id（如 ``model:qwen2.5-7b:v1``）；本执行器
    按设备绑定映射回本地模型名（``edge_devices()[device_id].model_id``），并绑定该设备的
    端侧推理端点（``base_url``），再交 :class:`edge_env.EdgeModelExecutor` 真实跑本地推理
    （与 ``edge_env.EdgeRemoteChannel`` 的「device_id 映射回模型」一致）。``executor`` 可
    注入 fake 供单测；None 时惰性构建绑定该设备端点的真实本地客户端（真正要跑端侧推理
    才读端点）。
    """

    def __init__(self, device_id: str, executor: ModelExecutor | None = None) -> None:
        device = edge_devices().get(device_id)
        if device is None:
            raise UnknownDeviceError(device_id)
        self._device_id = device_id
        self._local_model = device.model_id
        self._edge = executor if executor is not None else EdgeModelExecutor(base_url=device.base_url)

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def local_model(self) -> str:
        """该设备绑定的本地模型名（端侧实际执行的模型）。"""
        return self._local_model

    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        # model_id 是 router 首选画像 id；端侧以 device→本地模型绑定为准。
        return self._edge.execute(self._local_model, ctx)


# ---------------------------------------------------------------- 组网节点构建


def build_mesh_node(
    device_id: str,
    medium: SparkLinkMedium,
    edge_executor: ModelExecutor | None = None,
    psk: bytes = DEFAULT_MESH_PSK,
) -> MeshNode:
    """在一台端侧设备上构建组网节点（真实可执行状态 + 星闪 radio + reconcile 执行器）。

    ``edge_executor`` 为该设备端侧推理的底层执行器（默认真实 :class:`EdgeModelExecutor`；
    单测注入 fake）；内部包一层 :class:`EdgeProfileExecutor` 做画像→本地模型 reconcile。
    """
    state = edge_device_state(device_id)
    radio = InMemorySparkLinkRadio(device_id, medium, psk=psk)
    executor = EdgeProfileExecutor(device_id, edge_executor)
    return MeshNode(state, radio, executor, psk=psk)


def build_edge_mesh(
    device_ids: Iterable[str],
    medium: SparkLinkMedium,
    edge_executor: ModelExecutor | None = None,
    psk: bytes = DEFAULT_MESH_PSK,
) -> dict[str, MeshNode]:
    """在共享星闪介质上构建一组端侧设备节点（device_id → MeshNode）。"""
    return {
        device_id: build_mesh_node(device_id, medium, edge_executor=edge_executor, psk=psk)
        for device_id in device_ids
    }


def wire_edge_agent(
    local_node: MeshNode,
    edge_executor: ModelExecutor | None = None,
    discount: DiscountFn | None = None,
) -> tuple[InstanceSelector, Agent]:
    """本地设备的三接口真机接线：返回 ``(selector, agent)``（复用 agent.py 纯逻辑）。

    - ``selector``：实例选择层，只依赖本地节点的 :class:`mesh_env.MeshDeviceRegistry`
      （星闪发现邻居）查设备状态；
    - ``agent``：``RemoteChannel`` = 本地节点的 :class:`mesh_env.MeshRemoteChannel`
      （星闪直连）；``ModelExecutor``（上云兜底）= 本地设备的
      :class:`EdgeProfileExecutor`（端侧本地推理降档兜底）。

    fallback / 锁 / 换机 / 上云 逻辑由 agent.py 承担，此处只注入三接口真机实现。
    """
    fallback = EdgeProfileExecutor(local_node.device_id, edge_executor)
    selector = InstanceSelector(local_node.registry, discount=discount)
    agent = Agent(selector, local_node.channel, fallback)
    return selector, agent


__all__ = [
    "EDGE_DEVICE_PROFILES",
    "EdgeProfileExecutor",
    "edge_device_state",
    "build_mesh_node",
    "build_edge_mesh",
    "wire_edge_agent",
]