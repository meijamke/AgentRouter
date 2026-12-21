"""M3-① / M3-⑦a edge_env.py 单测（注入 fake client/executor，无网络无真实模型，只验控制流）。

验证：
- ``EDGE_DEVICES`` / ``edge_devices``：三档设备各绑定 per-device ``base_url + model_id``，
  环境变量 ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` / ``AGENTROUTER_EDGE_MODEL_<TIER>`` 可覆盖
  （真机 IP 仅默认值，不硬编码）；
- ``EDGE_DEVICE_MODELS``：device-weak/medium/strong 各绑定一个非空本地模型名（派生默认值）；
- ``edge_base_url``：默认返回本机 Ollama 端点，环境变量可覆盖；
- ``LocalApiClient``：只构造（base_url / timeout 落对），不真实跑网络；
- ``EdgeModelExecutor``：注入 fake client 测「ctx → messages → complete → (output, latency)」
  及「status != ok → 抛 ModelExecutionError」的控制流；``base_url`` 绑定到默认客户端；
- ``EdgeRemoteChannel``：注入 fake executor 测「device_id → 本地模型名映射 → execute」
  及「未知设备 → UnknownDeviceError」；无注入时按设备构建绑定各自端点的 executor。

真实本地推理由 ``smoke_edge_inference.py`` 单独跑，不进 pytest。
"""

from __future__ import annotations

import pytest

from device_env import ModelExecutionError, UnknownDeviceError
from edge_env import (
    DEFAULT_EDGE_BASE_URL,
    EDGE_DEVICE_MODELS,
    EDGE_DEVICES,
    EDGE_ENDPOINT_ENV,
    EDGE_MAX_TOKENS,
    EDGE_TIMEOUT_S,
    EdgeModelExecutor,
    EdgeRemoteChannel,
    LocalApiClient,
    edge_base_url,
    edge_devices,
)
from scoring_pipeline import ApiResult


# ---------------------------------------------------------------- 设备绑定

def test_edge_device_models_binds_three_tiers():
    assert set(EDGE_DEVICE_MODELS) == {"device-weak", "device-medium", "device-strong"}
    for local_model in EDGE_DEVICE_MODELS.values():
        assert isinstance(local_model, str) and local_model.strip()


def test_edge_base_url_defaults_to_local_ollama(monkeypatch):
    monkeypatch.delenv(EDGE_ENDPOINT_ENV, raising=False)
    assert edge_base_url() == DEFAULT_EDGE_BASE_URL


def test_edge_base_url_env_override(monkeypatch):
    monkeypatch.setenv(EDGE_ENDPOINT_ENV, "http://192.168.1.5:11434/v1/")
    assert edge_base_url() == "http://192.168.1.5:11434/v1"


# ---------------------------------------------------------------- 每设备端点解析（M3-⑦a）

def test_edge_devices_bind_three_distinct_endpoints():
    devices = edge_devices()
    assert set(devices) == {"device-weak", "device-medium", "device-strong"}
    # 2 主机 3 端点：strong@jiuwen:8081 / medium@synco:8090 / weak@synco:8091。
    assert devices["device-weak"].base_url == "http://192.168.3.4:8091/v1"
    assert devices["device-medium"].base_url == "http://192.168.3.4:8090/v1"
    assert devices["device-strong"].base_url == "http://192.168.3.5:8081/v1"
    # 三档真实异构模型名（非 M3-① 的 qwen3:0.6b 占位）。
    assert devices["device-weak"].model_id == "Qwen3.5-0.8B-4bit"
    assert devices["device-medium"].model_id == "Qwen3.5-9B-4bit"
    assert devices["device-strong"].model_id == "Qwen3.8-27B-4bit"


def test_edge_devices_profile_id_matches_served_tier():
    devices = edge_devices()
    assert devices["device-weak"].profile_id == "model:qwen2.5-7b:v1"
    assert devices["device-medium"].profile_id == "model:qwen2.5-32b:v1"
    assert devices["device-strong"].profile_id == "model:deepseek-v4.1-flash:v1"


def test_edge_devices_env_override_base_url_and_model(monkeypatch):
    monkeypatch.setenv("AGENTROUTER_EDGE_BASE_URL_STRONG", "http://10.0.0.9:9999/v1/")
    monkeypatch.setenv("AGENTROUTER_EDGE_MODEL_STRONG", "custom-27b")
    devices = edge_devices()
    # 只覆盖 strong 档；端点覆盖时剔除尾部斜杠；模型名覆盖生效。
    assert devices["device-strong"].base_url == "http://10.0.0.9:9999/v1"
    assert devices["device-strong"].model_id == "custom-27b"
    # 其余档位不受影响，仍为默认值。
    assert devices["device-medium"].base_url == "http://192.168.3.4:8090/v1"
    assert devices["device-medium"].model_id == "Qwen3.5-9B-4bit"


def test_edge_devices_returns_fresh_objects_each_call():
    a = edge_devices()["device-weak"]
    b = edge_devices()["device-weak"]
    assert a is not b
    assert a == b


def test_executor_binds_base_url_to_default_client():
    executor = EdgeModelExecutor(base_url="http://192.168.3.5:8081/v1")
    assert executor._ensure_client().base_url == "http://192.168.3.5:8081/v1"


def test_remote_channel_builds_per_device_executor_with_base_url(monkeypatch):
    monkeypatch.setenv("AGENTROUTER_EDGE_BASE_URL_STRONG", "http://10.1.2.3:9999/v1/")
    channel = EdgeRemoteChannel()  # 无注入 executor → 按设备惰性构建绑定各自端点的执行器
    executor = channel._executor_for(edge_devices()["device-strong"])
    assert isinstance(executor, EdgeModelExecutor)
    assert executor._ensure_client().base_url == "http://10.1.2.3:9999/v1"


# ---------------------------------------------------------------- LocalApiClient

def test_local_api_client_stores_base_url_and_timeout():
    client = LocalApiClient(base_url="http://127.0.0.1:11434/v1", timeout=10.0, max_tokens=64)
    assert client.base_url == "http://127.0.0.1:11434/v1"
    assert client.timeout == 10.0
    assert client.max_tokens == 64


def test_local_api_client_defaults():
    client = LocalApiClient()
    assert client.base_url == DEFAULT_EDGE_BASE_URL
    assert client.timeout == EDGE_TIMEOUT_S
    assert client.max_tokens == EDGE_MAX_TOKENS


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
        "raw_output": "local answer",
        "input_tokens": 10,
        "output_tokens": 5,
        "latency_ms": 8500.0,
    }
    base.update(kwargs)
    return _FakeClient(ApiResult(**base))


def test_executor_returns_output_and_latency_on_ok():
    client = _fake_client()
    executor = EdgeModelExecutor(client=client)
    output, latency = executor.execute("qwen3:0.6b", "assembled context")
    assert output == "local answer"
    assert latency == 8500.0


def test_executor_wraps_ctx_into_single_user_message():
    client = _fake_client()
    executor = EdgeModelExecutor(client=client)
    executor.execute("qwen3:0.6b", "ctx text")

    assert client.calls == [("qwen3:0.6b", [{"role": "user", "content": "ctx text"}])]


def test_executor_passes_local_model_name_verbatim():
    client = _fake_client()
    executor = EdgeModelExecutor(client=client)
    executor.execute("qwen3:1.7b", "ctx")
    assert client.calls[0][0] == "qwen3:1.7b"


def test_executor_raises_on_timeout_status():
    client = _fake_client(status="timeout", raw_output="", latency_ms=120000.0, error="timed out")
    executor = EdgeModelExecutor(client=client)
    with pytest.raises(ModelExecutionError) as exc:
        executor.execute("qwen3:0.6b", "ctx")
    assert exc.value.status == "timeout"
    assert exc.value.latency_ms == 120000.0


def test_executor_raises_on_error_status():
    client = _fake_client(status="error", raw_output="", latency_ms=3.0, error="model not found")
    executor = EdgeModelExecutor(client=client)
    with pytest.raises(ModelExecutionError) as exc:
        executor.execute("qwen3:0.6b", "ctx")
    assert exc.value.status == "error"
    assert "model not found" in exc.value.detail


# ---------------------------------------------------------------- RemoteChannel

class _FakeExecutor:
    """记录调用并回传预设 (output, latency)。"""

    def __init__(self, result: tuple[str, float] = ("out", 7.5)) -> None:
        self.result = result
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        return self.result


def test_remote_channel_maps_device_id_to_local_model_and_delegates():
    executor = _FakeExecutor(result=("via-device", 42.0))
    channel = EdgeRemoteChannel(executor=executor)

    output, latency = channel.call("device-medium", "ignored-model-id", "ctx text")

    assert (output, latency) == ("via-device", 42.0)
    assert executor.calls == [(EDGE_DEVICE_MODELS["device-medium"], "ctx text")]


def test_remote_channel_resolves_each_known_device_to_its_local_model():
    executor = _FakeExecutor()
    channel = EdgeRemoteChannel(executor=executor)

    for device_id in ("device-weak", "device-medium", "device-strong"):
        channel.call(device_id, "ignored", "a")

    called_models = [model_id for model_id, _ in executor.calls]
    assert called_models == [
        EDGE_DEVICE_MODELS["device-weak"],
        EDGE_DEVICE_MODELS["device-medium"],
        EDGE_DEVICE_MODELS["device-strong"],
    ]


def test_remote_channel_unknown_device_raises():
    channel = EdgeRemoteChannel(executor=_FakeExecutor())
    with pytest.raises(UnknownDeviceError):
        channel.call("device-ghost", "qwen3:0.6b", "ctx")


def test_remote_channel_propagates_executor_failure():
    class _BoomExecutor:
        def execute(self, model_id: str, ctx) -> tuple[str, float]:
            raise ModelExecutionError(model_id, "error", 1.0, "boom")

    channel = EdgeRemoteChannel(executor=_BoomExecutor())
    with pytest.raises(ModelExecutionError):
        channel.call("device-medium", "ignored", "ctx")


# ---------------------------------------------------------------- LocalApiClient.complete（T3）

def _fake_completions(response=None, exc=None):
    class _Completions:
        def __init__(self):
            self.calls: list[dict] = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if exc is not None:
                raise exc
            return response

    return _Completions()


def _local_client_with(response=None, exc=None):
    from types import SimpleNamespace

    client = LocalApiClient(base_url="http://127.0.0.1:11434/v1", timeout=10.0, max_tokens=64)
    completions = _fake_completions(response, exc)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_local_api_client_complete_parses_usage_and_passes_max_tokens():
    from types import SimpleNamespace

    usage = SimpleNamespace(input_tokens=20, output_tokens=11)
    message = SimpleNamespace(content="edge answer", tool_calls=[])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    response = SimpleNamespace(choices=[choice], usage=usage)

    client, completions = _local_client_with(response=response)
    result = client.complete("qwen3:0.6b", [{"role": "user", "content": "hi"}])

    assert result.status == "ok"
    assert result.raw_output == "edge answer"
    assert result.input_tokens == 20
    assert result.output_tokens == 11
    assert completions.calls[0]["model"] == "qwen3:0.6b"
    assert completions.calls[0]["max_tokens"] == 64


def test_local_api_client_complete_legacy_usage_fallback():
    from types import SimpleNamespace

    usage = SimpleNamespace(prompt_tokens=8, completion_tokens=3)
    message = SimpleNamespace(content="x", tool_calls=[])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    response = SimpleNamespace(choices=[choice], usage=usage)

    client, _ = _local_client_with(response=response)
    result = client.complete("qwen3:0.6b", [])
    assert result.input_tokens == 8
    assert result.output_tokens == 3


def test_local_api_client_complete_timeout_and_error():
    from openai import APITimeoutError

    import httpx

    client, _ = _local_client_with(exc=APITimeoutError(request=httpx.Request("POST", "http://127.0.0.1/v1")))
    assert client.complete("qwen3:0.6b", []).status == "timeout"

    client, _ = _local_client_with(exc=RuntimeError("model not pulled"))
    assert client.complete("qwen3:0.6b", []).status == "error"