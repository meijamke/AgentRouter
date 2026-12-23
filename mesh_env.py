"""M3-② 星闪组网骨架：发现 + 认证 + 直连 + 断连恢复（docs/M3-详细设计.md §2②、§5②③）。

M3 把 M1/M2 的「云 API 模拟设备间路由」换成「星闪（NearLink）近距离直连」。本模块在
可 mock 的星闪硬件接口（:class:`interfaces.SparkLinkRadio`）之上实现组网控制流：

- :class:`MeshAuthenticator`：设备间握手认证（challenge-response + 共享密钥 HMAC-SHA256）；
- :class:`MeshNode`：单台设备的组网节点（广播自身状态 + 应答认证 + 处理直连请求）；
- :class:`MeshDeviceRegistry`：``DeviceRegistry`` 真机实现 —— 星闪发现邻居设备 → ``query()``；
- :class:`MeshRemoteChannel`：``RemoteChannel`` 真机实现 —— 跨设备直连走组网（替代 M1 云 API）；
- :class:`SparkLinkMedium` / :class:`InMemorySparkLinkRadio`：内存里的 mock 星闪硬件
  （共享射频介质），供单测先验组网控制流，真硬件 M3 后期接。

关键点：

- **只验组网控制流，不验真实射频**：mock 介质模拟「广播/扫描/握手/链路/断连」，
  组网层（发现/认证/直连/恢复）逻辑真跑、全分支单测；
- **不新写路由逻辑**：实例选择层（agent.InstanceSelector）/agent 复用 M1，只换
  ``DeviceRegistry`` / ``RemoteChannel`` 的真机实现，fallback 逻辑不变；
- **直连语义**：``RemoteChannel.call(device_id, model_id, ctx)`` 把请求经星闪链路发给
  对端，对端用本地 ``ModelExecutor`` 执行 ``model_id`` 并回传 ``(output, latency)``；
  失败/断连抛异常（``UnknownDeviceError`` / ``AuthenticationError`` / ``LinkLostError`` /
  ``ModelExecutionError``），由 agent 的换机/上云兜底；
- **认证是握手控制流**：共享 PSK 只是骨架占位（同一张网的设备共用），真实密钥协商/分发
  与身份凭证 M3 后期接；这里验证「挑战→响应→校验」的控制流与失败分支。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import Callable

from interfaces import (
    CallFailure,
    Context,
    DeviceState,
    InferenceResult,
    ModelExecutionError,
    ModelExecutor,
    UnknownDeviceError,
)
from interfaces.sparklink import (
    LINK_RECV_TIMEOUT_MS,
    LinkId,
    LinkState,
    PeerAdvertisement,
    SparkLinkRadio,
)

# ---------------------------------------------------------------- 常量

# 握手认证默认共享密钥（骨架先验控制流；真实密钥协商/分发与身份凭证 M3 后期接）。
# 加入同一张网的设备共用同一把 PSK。
DEFAULT_MESH_PSK = b"agentrouter-mesh-psk"


# ---------------------------------------------------------------- 异常


class AuthenticationError(CallFailure):
    """设备间握手认证失败（挑战-响应校验不通过，对端密钥不匹配/未应答）。"""

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        super().__init__(f"与设备 {device_id} 的握手认证失败")


class LinkLostError(ConnectionError):
    """星闪数据链路断连（发送/接收失败，或对端离线无法建链）。"""

    def __init__(self, link: LinkId) -> None:
        self.link = link
        super().__init__(f"星闪链路 {link} 断连")


# ---------------------------------------------------------------- 直连 wire 格式


def _encode_request(model_id: str, ctx: Context) -> bytes:
    """把 (model_id, ctx) 序列化成直连请求字节（JSON，真硬件沿用同一 wire 格式）。"""
    return json.dumps({"model_id": model_id, "ctx": ctx}, ensure_ascii=False).encode("utf-8")


def _decode_request(payload: bytes) -> tuple[str, Context]:
    data = json.loads(payload.decode("utf-8"))
    return data["model_id"], data["ctx"]


def _encode_response(status: str, output: str, latency_ms: float) -> bytes:
    return json.dumps(
        {"status": status, "output": output, "latency_ms": latency_ms}, ensure_ascii=False
    ).encode("utf-8")


def _decode_response(payload: bytes, model_id: str) -> InferenceResult:
    data = json.loads(payload.decode("utf-8"))
    status = data.get("status", "error")
    if status == "ok":
        return data["output"], float(data["latency_ms"])
    # 对端执行失败：统一抛 ModelExecutionError（复用 M1 语义，agent 换机/上云兜底）。
    raise ModelExecutionError(model_id, status, float(data.get("latency_ms", 0.0)), data.get("output", ""))


# ---------------------------------------------------------------- 握手认证


class MeshAuthenticator:
    """设备间握手认证（challenge-response + 共享密钥 HMAC-SHA256）。

    只做控制流：生随机挑战 → 交星闪硬件 :meth:`SparkLinkRadio.authenticate` 拿对端响应
    → 用本端密钥校验 HMAC。成功记入 ``_authenticated``（同设备后续直连免重复握手）。
    """

    def __init__(self, radio: SparkLinkRadio, psk: bytes = DEFAULT_MESH_PSK) -> None:
        self._radio = radio
        self._psk = psk
        self._authenticated: set[str] = set()

    def is_authenticated(self, peer_id: str) -> bool:
        return peer_id in self._authenticated

    def authenticate(self, peer_id: str) -> bool:
        """握手一次，返回是否认证通过；通过则缓存在已认证集合。"""
        challenge = secrets.token_bytes(16)
        response = self._radio.authenticate(peer_id, challenge)
        expected = hmac.new(self._psk, challenge, hashlib.sha256).digest()
        if hmac.compare_digest(response, expected):
            self._authenticated.add(peer_id)
            return True
        return False

    def invalidate(self, peer_id: str) -> None:
        """撤销某设备的已认证状态（断连恢复 / 重新握手用）。"""
        self._authenticated.discard(peer_id)


# ---------------------------------------------------------------- DeviceRegistry（星闪发现）


class MeshDeviceRegistry:
    """M3 ``DeviceRegistry`` 真机实现：星闪发现邻居 → ``query()``。

    ``discover()`` 扫描邻居广播并刷新邻居表（心跳）；``query()`` 返回当前邻居表。
    真正的「心跳定时」由部署层驱动（周期调 ``discover()``），骨架只给原语；
    设备停止广播（下线）则从下次 ``discover()`` 起不再出现（断连 → 发现层恢复）。
    """

    def __init__(self, radio: SparkLinkRadio) -> None:
        self._radio = radio
        self._neighbors: dict[str, DeviceState] = {}

    def discover(self) -> list[DeviceState]:
        """星闪扫描邻居广播，刷新邻居表，返回当前可发现的设备状态。"""
        ads = self._radio.scan()
        self._neighbors = {ad.device_id: ad.state for ad in ads}
        return list(self._neighbors.values())

    def query(self) -> list[DeviceState]:
        """返回当前邻居表（最近一次 ``discover()`` 的结果）。"""
        return list(self._neighbors.values())


# ---------------------------------------------------------------- RemoteChannel（星闪直连）


class MeshRemoteChannel:
    """M3 ``RemoteChannel`` 真机实现：跨设备直连走星闪组网（替代 M1 云 API）。

    ``call(device_id, model_id, ctx)`` 控制流：

    ① 校验 ``device_id`` 已发现（在 registry 邻居表），否则抛 ``UnknownDeviceError``；
    ② 认证（未认证则握手，失败抛 ``AuthenticationError``）；
    ③ 建立直连链路（已有链路断连则重建）；
    ④ 序列化 ``(model_id, ctx)`` 经链路发给对端，对端本地执行并回传 ``(output, latency)``；
    ⑤ 链路断连 → 关闭旧链路重建并重试一次（断连恢复）。
    """

    def __init__(
        self,
        radio: SparkLinkRadio,
        auth: MeshAuthenticator,
        registry: MeshDeviceRegistry,
    ) -> None:
        self._radio = radio
        self._auth = auth
        self._registry = registry
        self._links: dict[str, LinkId] = {}

    # ------------------------------------------------------------ 原语

    def _is_discovered(self, device_id: str) -> bool:
        return any(s.device_id == device_id for s in self._registry.query())

    def _ensure_authenticated(self, device_id: str) -> None:
        if self._auth.is_authenticated(device_id):
            return
        if not self._auth.authenticate(device_id):
            raise AuthenticationError(device_id)

    def _ensure_link(self, device_id: str) -> LinkId:
        """返回与 ``device_id`` 的直连链路；无链路或已断连则重建（关闭旧链路）。"""
        link = self._links.get(device_id)
        if link is None or self._radio.state(link) is LinkState.LOST:
            if link is not None:
                self._radio.close(link)  # 旧链路已毁，关闭后再重建
            self._links[device_id] = self._radio.open_link(device_id)
        return self._links[device_id]

    def _close_link(self, device_id: str) -> None:
        link = self._links.pop(device_id, None)
        if link is not None:
            self._radio.close(link)

    def _exchange_once(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        link = self._ensure_link(device_id)
        self._radio.send(link, _encode_request(model_id, ctx))
        raw = self._radio.recv(link)
        return _decode_response(raw, model_id)

    # ------------------------------------------------------------ 接口

    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        if not self._is_discovered(device_id):
            raise UnknownDeviceError(device_id)
        self._ensure_authenticated(device_id)
        try:
            return self._exchange_once(device_id, model_id, ctx)
        except LinkLostError:
            # 断连恢复：旧链路已毁，关闭重建后重试一次。
            self._close_link(device_id)
            return self._exchange_once(device_id, model_id, ctx)


# ---------------------------------------------------------------- 组网节点


class MeshNode:
    """单台设备的组网节点：广播自身状态 + 处理直连请求。

    组成该设备的 ``auth`` / ``registry`` / ``channel``，并：

    - 广播自身 ``DeviceState`` 成为可发现邻居；
    - 向介质注册直连请求处理器（mock 介质同步调用；真硬件上由节点的 ``serve()`` 循环替代）。
    """

    def __init__(
        self,
        state: DeviceState,
        radio: SparkLinkRadio,
        executor: ModelExecutor,
        psk: bytes = DEFAULT_MESH_PSK,
    ) -> None:
        self.device_id = state.device_id
        self.state = state
        self.radio = radio
        self._executor = executor
        self.auth = MeshAuthenticator(radio, psk)
        self.registry = MeshDeviceRegistry(radio)
        self.channel = MeshRemoteChannel(radio, self.auth, self.registry)
        radio.advertise(state)
        register = getattr(radio, "register_handler", None)
        if register is not None:
            register(self._handle_request)

    # ------------------------------------------------------------ 直连请求处理

    def _handle_request(self, payload: bytes) -> bytes:
        """处理对端直连请求：解码 (model_id, ctx) → 本地执行 → 编码 (output, latency)。"""
        model_id, ctx = _decode_request(payload)
        try:
            output, latency = self._executor.execute(model_id, ctx)
        except Exception as exc:  # noqa: BLE001 - 对端执行失败，携带错误回传（不本地重试）
            return _encode_response("error", str(exc), 0.0)
        return _encode_response("ok", output, latency)


# ---------------------------------------------------------------- mock 星闪硬件（共享介质）


class _MediumLink:
    """介质里的一条直连链路：发起端 → 响应端的字节请求/响应。"""

    __slots__ = ("link_id", "initiator", "responder", "state", "request", "response")

    def __init__(self, link_id: LinkId, initiator: str, responder: str) -> None:
        self.link_id = link_id
        self.initiator = initiator
        self.responder = responder
        self.state = LinkState.CONNECTED
        self.request: bytes | None = None
        self.response: bytes | None = None


class SparkLinkMedium:
    """内存里的共享星闪介质（mock 硬件，单测先验组网控制流，单线程同步）。

    模拟「射频空气」：各设备注册自己的 :class:`InMemorySparkLinkRadio` 与直连请求处理器；
    ``scan`` 看到所有正在广播的设备；``authenticate`` 把挑战路由给对端算响应；
    ``open_link`` 建立一条双向字节链路；``drop_link`` 模拟链路断连。
    """

    def __init__(self) -> None:
        self._radios: dict[str, InMemorySparkLinkRadio] = {}
        self._handlers: dict[str, Callable[[bytes], bytes]] = {}
        self._announced: dict[str, DeviceState] = {}
        self._links: dict[LinkId, _MediumLink] = {}
        self._seq = 0

    # ------------------------------------------------------------ 注册/广播

    def register_radio(self, radio: "InMemorySparkLinkRadio") -> None:
        self._radios[radio.device_id] = radio

    def set_handler(self, device_id: str, handler: Callable[[bytes], bytes]) -> None:
        self._handlers[device_id] = handler

    def set_announced(self, device_id: str, state: DeviceState) -> None:
        self._announced[device_id] = state

    def clear_announced(self, device_id: str) -> None:
        self._announced.pop(device_id, None)
        # 设备下线：其参与的链路一并断连（断连恢复测试用）。
        for link in self._links.values():
            if link.initiator == device_id or link.responder == device_id:
                link.state = LinkState.LOST

    # ------------------------------------------------------------ 发现/认证/链路

    def _next_link_id(self) -> LinkId:
        self._seq += 1
        return f"link-{self._seq}"

    def scan(self, exclude: str) -> list[PeerAdvertisement]:
        return [
            PeerAdvertisement(device_id, state)
            for device_id, state in self._announced.items()
            if device_id != exclude
        ]

    def authenticate(self, peer_id: str, challenge: bytes) -> bytes:
        peer = self._radios.get(peer_id)
        if peer is None:
            raise LinkLostError(f"peer-{peer_id}")
        return peer._answer_auth(challenge)

    def open_link(self, initiator: str, peer_id: str) -> LinkId:
        if peer_id not in self._announced:
            raise LinkLostError(f"link-to-{peer_id}")
        link = _MediumLink(self._next_link_id(), initiator, peer_id)
        self._links[link.link_id] = link
        return link.link_id

    def send(self, link_id: LinkId, payload: bytes) -> None:
        link = self._links[link_id]
        if link.state is LinkState.LOST:
            raise LinkLostError(link_id)
        link.request = payload

    def recv(self, link_id: LinkId, timeout_ms: float = LINK_RECV_TIMEOUT_MS) -> bytes:
        link = self._links[link_id]
        if link.state is LinkState.LOST:
            raise LinkLostError(link_id)
        if link.response is None:
            if link.request is None:
                # 未发请求就接收：骨架视为无响应（正常调用链是 send → recv）。
                raise LinkLostError(link_id)
            handler = self._handlers.get(link.responder)
            if handler is None:
                link.response = _encode_response("error", f"对端 {link.responder} 无处理器", 0.0)
            else:
                link.response = handler(link.request)
            link.request = None
        response = link.response
        link.response = None
        return response

    def close(self, link_id: LinkId) -> None:
        self._links.pop(link_id, None)

    def state(self, link_id: LinkId) -> LinkState:
        link = self._links.get(link_id)
        return LinkState.LOST if link is None else link.state

    def drop_link(self, link_id: LinkId) -> None:
        """模拟链路断连（断连恢复测试用）。"""
        link = self._links.get(link_id)
        if link is not None:
            link.state = LinkState.LOST

    def reveal_link(self, device_id: str) -> LinkId:
        """返回当前由 ``device_id`` 作为发起端持有的链路 id（测试断言用）。"""
        for link in self._links.values():
            if link.initiator == device_id:
                return link.link_id
        raise KeyError(device_id)


class InMemorySparkLinkRadio:
    """mock 星闪硬件：绑定共享介质，结构一致地实现 :class:`SparkLinkRadio`。

    单线程同步：``send`` 只投递请求，``recv`` 同步驱动对端处理器产出响应。
    真硬件（M3 后期）替换本类即可，组网层（mesh_env）不变。
    """

    def __init__(self, device_id: str, medium: SparkLinkMedium, psk: bytes = DEFAULT_MESH_PSK) -> None:
        self.device_id = device_id
        self._medium = medium
        self._psk = psk
        self._medium.register_radio(self)

    # ------------------------------------------------------------ 发现

    def advertise(self, state: DeviceState) -> PeerAdvertisement:
        self._medium.set_announced(self.device_id, state)
        return PeerAdvertisement(self.device_id, state)

    def stop_advertising(self) -> None:
        """停止广播（模拟下线；断连恢复测试用）。"""
        self._medium.clear_announced(self.device_id)

    def scan(self, timeout_ms: float = 0.0) -> list[PeerAdvertisement]:
        return self._medium.scan(self.device_id)

    # ------------------------------------------------------------ 认证

    def authenticate(self, peer_id: str, challenge: bytes) -> bytes:
        return self._medium.authenticate(peer_id, challenge)

    def _answer_auth(self, challenge: bytes) -> bytes:
        """本机作为应答方：用本机密钥算出挑战响应（介质路由调用）。"""
        return hmac.new(self._psk, challenge, hashlib.sha256).digest()

    # ------------------------------------------------------------ 直连

    def open_link(self, peer_id: str) -> LinkId:
        return self._medium.open_link(self.device_id, peer_id)

    def send(self, link: LinkId, payload: bytes) -> None:
        self._medium.send(link, payload)

    def recv(self, link: LinkId, timeout_ms: float = LINK_RECV_TIMEOUT_MS) -> bytes:
        return self._medium.recv(link, timeout_ms)

    def close(self, link: LinkId) -> None:
        self._medium.close(link)

    def state(self, link: LinkId) -> LinkState:
        return self._medium.state(link)

    # ------------------------------------------------------------ mock 专用

    def register_handler(self, handler: Callable[[bytes], bytes]) -> None:
        """注册直连请求处理器（mock 介质同步调用；真硬件上由节点 serve() 循环替代）。"""
        self._medium.set_handler(self.device_id, handler)