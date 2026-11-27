"""DeviceState 设备状态数据模型（架构 v26 §4.2，M1-详细设计 §5）。

内存/电量/温度/网络/负载是**实时采集的瞬态值**，不是静态「画像」（§4.2 已删「设备画像」术语）。
``DeviceState`` 是实例选择层经 ``DeviceRegistry.query()`` 拿到的设备状态快照。

按工单② 约定：``DeviceState`` 放独立文件，**不并入 schema.py**（schema.py 只放模型画像
``ModelProfile``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class NetworkInfo:
    """网络信息（类型 + 带宽 + 信号）。"""

    network_type: str  # 类型：WiFi / 5G / bluetooth / …（M3 换星闪）
    bandwidth_mbps: float  # 带宽（Mbps）
    signal_strength: float  # 信号强度，归一化 0.0–1.0


@dataclass(frozen=True, slots=True)
class DeviceState:
    """某设备实时采集的状态快照（架构 v26 §4.2 / §7）。

    字段对应 §4.2 表：在线 / 内存可用 / 电量 / 温度 / 网络 / 负载 / 部署模型列表 / 各模型 busy。
    """

    device_id: str  # 设备唯一标识
    online: bool  # 是否在线（发现模块）
    memory_available_gb: float  # 可用内存（GB），能否加载模型
    battery_pct: float  # 电量（0–100）
    temperature_c: float  # 温度（℃），是否过热降频
    network: NetworkInfo  # 网络（类型/带宽/信号）
    load: float  # CPU/GPU 负载，归一化 0.0–1.0
    deployed_models: tuple[str, ...]  # 该设备部署的模型画像 id 列表；空则不可路由
    model_busy: Mapping[str, bool] = field(default_factory=dict)  # 各模型 busy/idle（True=占用）
