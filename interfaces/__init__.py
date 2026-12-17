"""⑥a 三接口 + DeviceState 对外入口（M1-详细设计 §5，架构 v26 §3/§4.2）。

``from interfaces import DeviceState, DeviceRegistry, ModelExecutor, RemoteChannel``
即拿到 ⑥a 全部类型契约，供 ⑥b（模拟器实现）/⑥c（实例选择层纯逻辑）直接依赖。
"""

from __future__ import annotations

from interfaces.device_state import DeviceState, NetworkInfo
from interfaces.protocols import (
    CallFailure,
    Context,
    DeviceRegistry,
    InferenceResult,
    ModelExecutor,
    RemoteChannel,
)
from interfaces.sparklink import (
    LINK_RECV_TIMEOUT_MS,
    LinkId,
    LinkState,
    PeerAdvertisement,
    SparkLinkRadio,
)

__all__ = [
    "CallFailure",
    "Context",
    "InferenceResult",
    "DeviceState",
    "NetworkInfo",
    "DeviceRegistry",
    "ModelExecutor",
    "RemoteChannel",
    "LinkId",
    "LinkState",
    "PeerAdvertisement",
    "SparkLinkRadio",
    "LINK_RECV_TIMEOUT_MS",
]