"""⑥a 三接口 + DeviceState 的类型级单测。

验证：DeviceState 字段清晰 + 不可变；三接口是 typing.Protocol、方法签名类型注解完整；
结构性 mock（不继承协议）即可被接受，供 ⑥b/⑥c 直接依赖。
"""

from __future__ import annotations

import typing
from dataclasses import FrozenInstanceError
from typing import Protocol

import pytest

from interfaces import (
    Context,
    DeviceRegistry,
    DeviceState,
    InferenceResult,
    ModelExecutor,
    NetworkInfo,
    PeerAdvertisement,
    RemoteChannel,
    SparkLinkRadio,
)


def _network(**overrides) -> NetworkInfo:
    base: dict = {"network_type": "wifi", "bandwidth_mbps": 100.0, "signal_strength": 0.8}
    base.update(overrides)
    return NetworkInfo(**base)


def _device(**overrides) -> DeviceState:
    base: dict = {
        "device_id": "dev-1",
        "online": True,
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 38.0,
        "network": _network(),
        "load": 0.3,
        "deployed_models": ("model:qwen3-8b:v1", "model:qwen2.5-32b:v1"),
        "model_busy": {"model:qwen3-8b:v1": False, "model:qwen2.5-32b:v1": True},
    }
    base.update(overrides)
    return DeviceState(**base)


# ---- DeviceState ----

def test_device_state_fields():
    d = _device()
    assert d.device_id == "dev-1"
    assert d.online is True
    assert d.memory_available_gb == 8.0
    assert d.battery_pct == 80.0
    assert d.temperature_c == 38.0
    assert d.network.network_type == "wifi"
    assert d.network.bandwidth_mbps == 100.0
    assert d.network.signal_strength == 0.8
    assert d.load == 0.3
    assert d.deployed_models == ("model:qwen3-8b:v1", "model:qwen2.5-32b:v1")
    assert d.model_busy["model:qwen3-8b:v1"] is False
    assert d.model_busy["model:qwen2.5-32b:v1"] is True


def test_device_state_defaults_model_busy_empty():
    d = _device(model_busy={})
    assert d.model_busy == {}
    d2 = DeviceState(
        device_id="dev-2",
        online=False,
        memory_available_gb=0.0,
        battery_pct=5.0,
        temperature_c=42.0,
        network=_network(network_type="5g"),
        load=0.9,
        deployed_models=(),
    )
    assert d2.model_busy == {}  # 未传时默认为空


def test_device_state_immutable():
    d = _device()
    with pytest.raises(FrozenInstanceError):
        d.online = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        d.network = _network(network_type="5g")  # type: ignore[misc]


# ---- 三接口是 Protocol 且签名类型完整 ----

def test_three_interfaces_are_protocols():
    assert issubclass(DeviceRegistry, Protocol)
    assert issubclass(ModelExecutor, Protocol)
    assert issubclass(RemoteChannel, Protocol)
    # 各自定义了方法（非空协议）；M3-② DeviceRegistry 增补 discover()。
    assert callable(DeviceRegistry.query)
    assert callable(DeviceRegistry.discover)
    assert callable(ModelExecutor.execute)
    assert callable(RemoteChannel.call)


def test_device_registry_query_signature():
    hints = typing.get_type_hints(DeviceRegistry.query)
    assert hints["return"] == list[DeviceState]


def test_device_registry_discover_signature():
    # M3-②：DeviceRegistry 增加「发现邻居设备」。
    hints = typing.get_type_hints(DeviceRegistry.discover)
    assert hints["return"] == list[DeviceState]


def test_sparklink_radio_is_protocol_with_three_primitives():
    # M3-② 星闪硬件抽象是 Protocol，暴露 发现/认证/直连 三原语。
    assert issubclass(SparkLinkRadio, Protocol)
    for name in ("advertise", "scan", "authenticate", "open_link", "send", "recv", "close", "state"):
        assert callable(getattr(SparkLinkRadio, name)), name


def test_model_executor_execute_signature():
    hints = typing.get_type_hints(ModelExecutor.execute)
    assert hints["model_id"] is str
    assert hints["ctx"] is Context
    assert hints["return"] == InferenceResult


def test_remote_channel_call_signature():
    hints = typing.get_type_hints(RemoteChannel.call)
    assert hints["device_id"] is str
    assert hints["model_id"] is str
    assert hints["ctx"] is Context
    assert hints["return"] == InferenceResult


# ---- 结构性 mock（不继承协议，仅结构一致）----

class _FakeRegistry:
    def query(self) -> list[DeviceState]:
        return [_device()]


class _FakeExecutor:
    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        return ("ok", 12.3)


class _FakeChannel:
    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        return ("ok", 23.4)


def test_mock_registry_satisfies_contract_duck_typed():
    registry: DeviceRegistry = _FakeRegistry()  # type: ignore[assignment]
    states = registry.query()
    assert states[0].device_id == "dev-1"
    assert states[0].deployed_models == ("model:qwen3-8b:v1", "model:qwen2.5-32b:v1")


def test_mock_executor_and_channel_satisfy_contract_duck_typed():
    executor: ModelExecutor = _FakeExecutor()  # type: ignore[assignment]
    output, latency = executor.execute("model:qwen3-8b:v1", "hello")
    assert (output, latency) == ("ok", 12.3)

    channel: RemoteChannel = _FakeChannel()  # type: ignore[assignment]
    output, latency = channel.call("dev-1", "model:qwen3-8b:v1", "hello")
    assert (output, latency) == ("ok", 23.4)