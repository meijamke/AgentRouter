"""⑥b 模拟器 device_env.py 的单测（注入 fake client/executor，无网络无密钥）。

验证：
- ``StaticDeviceRegistry``：静态 mock 设备表（3 台、1 设备 = 1 画像、合理占位值、每次新 list）；
- ``CloudModelExecutor``：注入 fake client 测「ctx → messages → complete → (output, latency)」
  及「status != ok → 抛 ModelExecutionError」的控制流；
- ``CloudRemoteChannel``：注入 fake executor 测「device_id → 画像 id 映射 → execute」及
  「未知设备 → UnknownDeviceError」。

只验控制流，不验设备选择/跨设备语义（M1 设备退化为同一批云模型，真机语义归 M3）。
"""

from __future__ import annotations

import pytest

from device_env import (
    DEVICE_MODELS,
    CloudModelExecutor,
    CloudRemoteChannel,
    ModelExecutionError,
    StaticDeviceRegistry,
    UnknownDeviceError,
)
from interfaces import DeviceState
from scoring_pipeline import ApiResult

MODEL_WEAK = "model:qwen2.5-7b:v1"
MODEL_MEDIUM = "model:qwen2.5-32b:v1"
MODEL_STRONG = "model:deepseek-v4.1-flash:v1"


# ---------------------------------------------------------------- DeviceRegistry


def test_static_registry_returns_three_devices():
    states = StaticDeviceRegistry().query()
    assert isinstance(states, list)
    assert len(states) == 3
    assert all(isinstance(s, DeviceState) for s in states)


def test_static_registry_device_model_mapping():
    by_id = {s.device_id: s for s in StaticDeviceRegistry().query()}
    assert set(by_id) == set(DEVICE_MODELS)
    assert by_id["device-weak"].deployed_models == (MODEL_WEAK,)
    assert by_id["device-medium"].deployed_models == (MODEL_MEDIUM,)
    assert by_id["device-strong"].deployed_models == (MODEL_STRONG,)


def test_static_registry_devices_all_online_idle_and_reasonable_telemetry():
    for s in StaticDeviceRegistry().query():
        assert s.online is True
        assert len(s.deployed_models) == 1
        model_id = s.deployed_models[0]
        assert s.model_busy == {model_id: False}

        # 合理占位值（内存/电量/温度/网络/负载）。
        assert s.memory_available_gb > 0
        assert 0.0 <= s.battery_pct <= 100.0
        assert 0.0 <= s.temperature_c <= 100.0
        assert s.network.bandwidth_mbps > 0
        assert 0.0 <= s.network.signal_strength <= 1.0
        assert 0.0 <= s.load <= 1.0


def test_static_registry_query_returns_fresh_list_each_call():
    registry = StaticDeviceRegistry()
    first = registry.query()
    first.clear()  # 调用方清空返回的 list，不应影响下一次 query。
    second = registry.query()
    assert len(second) == 3


def test_static_registry_discover_returns_same_static_table():
    # M3-② DeviceRegistry 增补 discover()；M1 静态表无真机发现，与 query 同义。
    registry = StaticDeviceRegistry()
    assert {s.device_id for s in registry.discover()} == set(DEVICE_MODELS)


# ---------------------------------------------------------------- ModelExecutor


class _FakeClient:
    """记录调用并回传预设 ApiResult。"""

    def __init__(self, result: ApiResult) -> None:
        self.result = result
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, model_id: str, messages) -> ApiResult:
        self.calls.append((model_id, list(messages)))
        return self.result


def _fake_client(**kwargs) -> _FakeClient:
    base = {
        "status": "ok",
        "raw_output": "hello world",
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 123.4,
    }
    base.update(kwargs)
    return _FakeClient(ApiResult(**base))


def test_executor_returns_output_and_latency_on_ok():
    client = _fake_client()
    executor = CloudModelExecutor(client=client)
    output, latency = executor.execute(MODEL_MEDIUM, "some assembled context")
    assert output == "hello world"
    assert latency == 123.4


def test_executor_wraps_ctx_into_single_user_message():
    client = _fake_client()
    executor = CloudModelExecutor(client=client)
    executor.execute(MODEL_MEDIUM, "ctx text")

    assert client.calls == [(MODEL_MEDIUM, [{"role": "user", "content": "ctx text"}])]


def test_executor_raises_on_timeout_status():
    client = _fake_client(status="timeout", raw_output="", latency_ms=45000.0, error="timed out")
    executor = CloudModelExecutor(client=client)
    with pytest.raises(ModelExecutionError) as exc:
        executor.execute(MODEL_MEDIUM, "ctx")
    assert exc.value.status == "timeout"
    assert exc.value.latency_ms == 45000.0


def test_executor_raises_on_error_status():
    client = _fake_client(status="error", raw_output="", latency_ms=3.0, error="401 unauthorized")
    executor = CloudModelExecutor(client=client)
    with pytest.raises(ModelExecutionError) as exc:
        executor.execute(MODEL_MEDIUM, "ctx")
    assert exc.value.status == "error"
    assert "401 unauthorized" in exc.value.detail


# ---------------------------------------------------------------- RemoteChannel


class _FakeExecutor:
    """记录调用并回传预设 (output, latency)。"""

    def __init__(self, result: tuple[str, float] = ("out", 7.5)) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        return self.result


def test_remote_channel_maps_device_id_to_model_and_delegates():
    executor = _FakeExecutor(result=("via-device", 42.0))
    channel = CloudRemoteChannel(executor=executor)

    output, latency = channel.call("device-medium", MODEL_MEDIUM, "ctx text")

    assert (output, latency) == ("via-device", 42.0)
    assert executor.calls == [(MODEL_MEDIUM, "ctx text")]


def test_remote_channel_resolves_each_known_device_to_its_model():
    executor = _FakeExecutor()
    channel = CloudRemoteChannel(executor=executor)

    channel.call("device-weak", "ignored-in-m1", "a")
    channel.call("device-strong", "ignored-in-m1", "b")

    called_models = [model_id for model_id, _ in executor.calls]
    assert called_models == [MODEL_WEAK, MODEL_STRONG]


def test_remote_channel_unknown_device_raises():
    channel = CloudRemoteChannel(executor=_FakeExecutor())
    with pytest.raises(UnknownDeviceError):
        channel.call("device-ghost", MODEL_MEDIUM, "ctx")


def test_remote_channel_propagates_executor_failure():
    class _BoomExecutor:
        def execute(self, model_id: str, ctx) -> tuple[str, float]:
            raise ModelExecutionError(model_id, "error", 1.0, "boom")

    channel = CloudRemoteChannel(executor=_BoomExecutor())
    with pytest.raises(ModelExecutionError):
        channel.call("device-medium", MODEL_MEDIUM, "ctx")