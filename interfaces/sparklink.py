"""星闪（NearLink）硬件抽象协议（可 mock；真硬件 M3 后期接）。

与三接口（``ModelExecutor`` / ``DeviceRegistry`` / ``RemoteChannel``）同层：只定义类型
契约、**不做实现**、严禁 import 真机 / 星闪 SDK / 锁库。组网骨架（``mesh_env``）在本
协议之上实现「发现 + 认证 + 直连 + 断连恢复」，单测用内存介质
:class:`mesh_env.SparkLinkMedium` 提供的 mock 星闪硬件先验控制流；真硬件实现（M3 后期）
只要结构一致即可替换，组网控制流不变。

协议拆成三个原语：

- **发现**：:meth:`SparkLinkRadio.advertise` 广播自身状态，:meth:`SparkLinkRadio.scan`
  扫描附近广播 → 邻居设备表；
- **认证（无连接握手）**：:meth:`SparkLinkRadio.authenticate` 向邻居发认证挑战并拿回
  其对挑战的响应（响应由对端安全芯片用其密钥算出，本端上层再校验，见
  :class:`mesh_env.MeshAuthenticator`）；
- **直连数据链路**：:meth:`SparkLinkRadio.open_link` 建立链路，
  :meth:`SparkLinkRadio.send` / :meth:`SparkLinkRadio.recv` 传字节，
  :meth:`SparkLinkRadio.state` 查链路状态（断连恢复用）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from interfaces.device_state import DeviceState

# 数据链路 id（真硬件为星闪链路句柄；mock 用字符串）。
LinkId = str

# 直连默认接收超时（毫秒），真机星闪传输时延体系在 M3-③ 接。
LINK_RECV_TIMEOUT_MS = 5000.0


class LinkState(str, Enum):
    """数据链路状态（断连恢复用）。"""

    CONNECTED = "connected"
    LOST = "lost"


@dataclass(frozen=True, slots=True)
class PeerAdvertisement:
    """扫描发现的邻居广播：设备 id + 该设备当前状态快照。

    星闪发现阶段邻居周期性广播自身状态（``device_id`` + 实时 :class:`DeviceState`），
    本机扫描后据此重建邻居表，供 ``DeviceRegistry.query()`` 返回。
    """

    device_id: str
    state: DeviceState


class SparkLinkRadio(Protocol):
    """星闪硬件抽象（可 mock）：发现 + 无连接握手 + 直连数据链路三原语。

    只描述「对硬件要什么」，不做实现；mock 介质（``mesh_env.SparkLinkMedium``）与真硬件
    实现结构一致即可替换。链路是**字节流**——上层（``mesh_env``）负责请求/响应序列化。
    """

    def advertise(self, state: DeviceState) -> PeerAdvertisement:
        """广播本机存在与其当前状态快照，供邻居发现。"""
        ...

    def scan(self, timeout_ms: float = 0.0) -> list[PeerAdvertisement]:
        """扫描附近广播，返回当前可发现的邻居设备。"""
        ...

    def authenticate(self, peer_id: str, challenge: bytes) -> bytes:
        """向 ``peer_id`` 发起无连接认证挑战，返回其对挑战的响应。

        响应由对端安全芯片用其密钥算出（mock 介质里用对端 PSK 做 HMAC）；本端上层
        校验该响应以完成握手（:class:`mesh_env.MeshAuthenticator`）。
        """
        ...

    def open_link(self, peer_id: str) -> LinkId:
        """与 ``peer_id`` 建立直连数据链路，返回链路 id。"""
        ...

    def send(self, link: LinkId, payload: bytes) -> None:
        """在链路上发送字节（尽力发送）。"""
        ...

    def recv(self, link: LinkId, timeout_ms: float = LINK_RECV_TIMEOUT_MS) -> bytes:
        """在链路上接收字节（阻塞至超时）。"""
        ...

    def close(self, link: LinkId) -> None:
        """关闭链路。"""
        ...

    def state(self, link: LinkId) -> LinkState:
        """查询链路状态（``CONNECTED`` / ``LOST``，断连恢复用）。"""
        ...
