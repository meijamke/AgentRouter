"""⑥a 三接口 + DeviceState + KV 迁移四段骨架 对外入口（M1-详细设计 §5，架构 v26 §3/§4.2）。

``from interfaces import DeviceState, DeviceRegistry, ModelExecutor, RemoteChannel``
即拿到 ⑥a 全部类型契约，供 ⑥b（模拟器实现）/⑥c（实例选择层纯逻辑）直接依赖。

M3-⑥a 的 KV 迁移四段（``KVSerializer`` / ``KVTransport`` / ``KVDeserializer`` /
``KVResumer``）+ 数据类型（``KVMetadata`` / ``KVPayload`` 等）也从这里导出。
"""

from __future__ import annotations

from interfaces.device_state import DeviceState, NetworkInfo
from interfaces.errors import (
    CloudNotAllowedError,
    ModelExecutionError,
    UnknownDeviceError,
)
from interfaces.kv_migration import (
    KVAlignment,
    KVDeserializer,
    KVMetadata,
    KVMigrationResult,
    KVModelSpec,
    KVPayload,
    KVResumeOutcome,
    KVResumer,
    KVSerializer,
    KVTransport,
    check_alignment,
    migrate_kv,
)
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
    "ModelExecutionError",
    "UnknownDeviceError",
    "CloudNotAllowedError",
    "LinkId",
    "LinkState",
    "PeerAdvertisement",
    "SparkLinkRadio",
    "LINK_RECV_TIMEOUT_MS",
    "KVModelSpec",
    "KVMetadata",
    "KVPayload",
    "KVAlignment",
    "KVResumeOutcome",
    "KVMigrationResult",
    "KVSerializer",
    "KVTransport",
    "KVDeserializer",
    "KVResumer",
    "check_alignment",
    "migrate_kv",
]