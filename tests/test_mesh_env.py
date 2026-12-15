"""M3-② mesh_env.py 组网骨架单测（内存介质 mock 星闪硬件，无真射频，只验控制流）。

覆盖工单验收要求的全部分支：
- 多设备发现（scan 排除自身 / 下线不再被发现 / 重新上线再被发现）；
- 认证（握手成功 / 密钥不匹配失败 / invalidate）；
- 直连（对端执行并回传 / 未知设备 / 认证失败 / 对端执行失败）；
- 断连恢复（链路断连重建重试 / 设备下线→上线 发现层恢复）；
- 端到端：mesh registry/channel 接入 M1 的 InstanceSelector/Agent（路由纯逻辑复用不改）。

真实射频不验（真硬件 M3 后期接）；对端执行用注入 fake（不碰网络/真实模型）。
"""

from __future__ import annotations

import pytest

from agent import Agent, InstanceSelector
from device_env import ModelExecutionError, UnknownDeviceError
from interfaces import DeviceState, NetworkInfo
from mesh_env import (
    DEFAULT_MESH_PSK,
    AuthenticationError,
    InMemorySparkLinkRadio,
    MeshAuthenticator,
    MeshNode,
    SparkLinkMedium,
)

MODEL_MID = "model:mid:v1"
MODEL_OTHER = "model:other:v1"


def make_state(device_id: str, model_id: str = MODEL_MID, **overrides) -> DeviceState:
    """组装一台默认健康、在线、部署了 ``model_id`` 的设备状态快照。"""
    base: dict = {
        "device_id": device_id,
        "online": True,
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 40.0,
        "network": NetworkInfo("sparklink", 100.0, 0.8),
        "load": 0.3,
        "deployed_models": (model_id,),
        "model_busy": {model_id: False},
    }
    base.update(overrides)
    return DeviceState(**base)


class EchoExecutor:
    """记录调用并回传预设结果（对端本地执行 fake）。"""

    def __init__(self, result: tuple[str, float] | None = None) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        if self.result is not None:
            return self.result
        return (f"echo:{ctx}", 3.5)


class BoomExecutor:
    """对端执行必然失败，验证错误跨链路回传。"""

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        raise ModelExecutionError(model_id, "error", 1.0, "boom")


def make_network():
    """三设备 + 共享介质：a 为本地，b/c 为邻居（不同部署模型）。"""
    medium = SparkLinkMedium()
    exec_b = EchoExecutor()
    exec_c = EchoExecutor(result=("c-out", 9.9))
    node_a = MeshNode(
        make_state("device-a", MODEL_OTHER),
        InMemorySparkLinkRadio("device-a", medium),
        EchoExecutor(),
    )
    node_b = MeshNode(
        make_state("device-b", MODEL_MID),
        InMemorySparkLinkRadio("device-b", medium),
        exec_b,
    )
    node_c = MeshNode(
        make_state("device-c", MODEL_OTHER),
        InMemorySparkLinkRadio("device-c", medium),
        exec_c,
    )
    return medium, node_a, node_b, node_c, exec_b, exec_c


# ---------------------------------------------------------------- 发现


def test_discover_returns_neighbors_excluding_self():
    _, node_a, _, _, _, _ = make_network()
    discovered = node_a.registry.discover()
    by_id = {s.device_id: s for s in discovered}
    assert set(by_id) == {"device-b", "device-c"}
    assert "device-a" not in by_id  # 扫描排除自身
    assert by_id["device-b"].deployed_models == (MODEL_MID,)
    assert by_id["device-b"].network.network_type == "sparklink"  # M3 换星闪
    assert all(s.online for s in discovered)


def test_query_reflects_latest_discovery():
    _, node_a, _, _, _, _ = make_network()
    assert node_a.registry.query() == []  # 未 discover 前邻居表为空
    node_a.registry.discover()
    assert {s.device_id for s in node_a.registry.query()} == {"device-b", "device-c"}


def test_offline_device_drops_from_discovery_then_recovers():
    medium, node_a, node_b, _, _, _ = make_network()
    node_a.registry.discover()
    assert {s.device_id for s in node_a.registry.query()} == {"device-b", "device-c"}

    # device-b 下线（停止广播）→ 下次 discover 不再出现。
    node_b.radio.stop_advertising()
    node_a.registry.discover()
    assert {s.device_id for s in node_a.registry.query()} == {"device-c"}

    # device-b 重新上线（再广播）→ discover 恢复。
    node_b.radio.advertise(node_b.state)
    node_a.registry.discover()
    assert {s.device_id for s in node_a.registry.query()} == {"device-b", "device-c"}


# ---------------------------------------------------------------- 认证


def test_auth_handshake_success_and_cache():
    _, node_a, _, _, _, _ = make_network()
    assert node_a.auth.is_authenticated("device-b") is False
    assert node_a.auth.authenticate("device-b") is True
    assert node_a.auth.is_authenticated("device-b") is True


def test_auth_handshake_fails_on_mismatched_psk():
    medium = SparkLinkMedium()
    radio_a = InMemorySparkLinkRadio("device-a", medium, psk=b"psk-a")
    radio_b = InMemorySparkLinkRadio("device-b", medium, psk=b"psk-b")
    node_a = MeshNode(make_state("device-a"), radio_a, EchoExecutor(), psk=b"psk-a")
    MeshNode(make_state("device-b"), radio_b, EchoExecutor(), psk=b"psk-b")

    assert node_a.auth.authenticate("device-b") is False
    assert node_a.auth.is_authenticated("device-b") is False


def test_auth_invalidate():
    _, node_a, _, _, _, _ = make_network()
    assert node_a.auth.authenticate("device-b") is True
    node_a.auth.invalidate("device-b")
    assert node_a.auth.is_authenticated("device-b") is False


# ---------------------------------------------------------------- 直连


def test_direct_connect_executes_on_peer_and_returns_result():
    _, node_a, _, _, exec_b, _ = make_network()
    node_a.registry.discover()
    output, latency = node_a.channel.call("device-b", MODEL_MID, "hello mesh")
    assert output == "echo:hello mesh"
    assert latency == 3.5
    assert exec_b.calls == [(MODEL_MID, "hello mesh")]  # model_id 经链路透传给对端执行


def test_direct_connect_unknown_device_raises():
    _, node_a, _, _, _, _ = make_network()
    node_a.registry.discover()
    with pytest.raises(UnknownDeviceError):
        node_a.channel.call("device-ghost", MODEL_MID, "ctx")


def test_direct_connect_requires_auth():
    medium = SparkLinkMedium()
    radio_a = InMemorySparkLinkRadio("device-a", medium, psk=b"psk-a")
    radio_b = InMemorySparkLinkRadio("device-b", medium, psk=b"psk-b")
    node_a = MeshNode(make_state("device-a"), radio_a, EchoExecutor(), psk=b"psk-a")
    MeshNode(make_state("device-b"), radio_b, EchoExecutor(), psk=b"psk-b")
    node_a.registry.discover()

    with pytest.raises(AuthenticationError):
        node_a.channel.call("device-b", MODEL_MID, "ctx")


def test_direct_connect_peer_execution_failure_propagates():
    medium = SparkLinkMedium()
    node_a = MeshNode(
        make_state("device-a"),
        InMemorySparkLinkRadio("device-a", medium),
        EchoExecutor(),
    )
    MeshNode(
        make_state("device-b", MODEL_MID),
        InMemorySparkLinkRadio("device-b", medium),
        BoomExecutor(),
    )
    node_a.registry.discover()

    with pytest.raises(ModelExecutionError) as exc:
        node_a.channel.call("device-b", MODEL_MID, "ctx")
    assert "boom" in exc.value.detail


# ---------------------------------------------------------------- 断连恢复


def test_link_drop_recovers_by_reopening():
    medium, node_a, _, _, _, _ = make_network()
    node_a.registry.discover()

    out1, _ = node_a.channel.call("device-b", MODEL_MID, "first")
    assert out1 == "echo:first"
    link1 = medium.reveal_link("device-a")

    medium.drop_link(link1)  # 模拟链路断连
    out2, _ = node_a.channel.call("device-b", MODEL_MID, "second")
    assert out2 == "echo:second"  # 断连恢复：重建链路后成功

    link2 = medium.reveal_link("device-a")
    assert link2 != link1  # 换用了新链路


def test_peer_offline_then_online_recovers_via_rediscovery():
    _, node_a, node_b, _, _, _ = make_network()
    node_a.registry.discover()

    assert node_a.channel.call("device-b", MODEL_MID, "before")[0] == "echo:before"

    # 下线：广播停止 + 链路断连；discover 后不再可发现 → call 抛未知设备。
    node_b.radio.stop_advertising()
    node_a.registry.discover()
    with pytest.raises(UnknownDeviceError):
        node_a.channel.call("device-b", MODEL_MID, "offline")

    # 重新上线：再广播 + discover 恢复 → call 成功（认证会话仍有效，链路重建）。
    node_b.radio.advertise(node_b.state)
    node_a.registry.discover()
    assert node_a.channel.call("device-b", MODEL_MID, "after")[0] == "echo:after"


# ---------------------------------------------------------------- 端到端（复用 M1 路由纯逻辑）


def test_mesh_registry_and_channel_wire_into_instance_selector_and_agent():
    medium, node_a, _, _, _, _ = make_network()
    node_a.registry.discover()

    # 实例选择层只依赖 DeviceRegistry；agent 只依赖 RemoteChannel/ModelExecutor。
    selector = InstanceSelector(node_a.registry)
    cloud_executor = EchoExecutor(result=("cloud-fallback", 1.0))
    agent = Agent(selector, node_a.channel, cloud_executor)

    _, (output, latency) = agent.run([MODEL_MID], "route to mesh peer")
    assert output == "echo:route to mesh peer"  # 命中 device-b（部署 MODEL_MID）直连执行
    assert latency == 3.5
    assert cloud_executor.calls == []  # 未上云


def test_mesh_selector_cloud_fallback_when_no_peer_deploys_model():
    medium, node_a, _, _, _, _ = make_network()
    node_a.registry.discover()

    selector = InstanceSelector(node_a.registry)
    cloud_executor = EchoExecutor(result=("cloud-fallback", 1.0))
    agent = Agent(selector, node_a.channel, cloud_executor)

    # 没有任何邻居部署 model:absent → 本地候选耗尽 → 上云。
    _, (output, latency) = agent.run(["model:absent:v1"], "no local peer")
    assert output == "cloud-fallback"
    assert cloud_executor.calls == [("model:absent:v1", "no local peer")]
