"""⑥b 模拟器实现：三个可 mock 接口的 M1 实现（docs/M1-详细设计.md §5、§10）。

M1 设备退化为「同一批云模型」——不做真机（星闪/锁/真实延迟/真实设备状态归 M3）。
本模块给出三接口的 M1 模拟器：

- :class:`StaticDeviceRegistry`：静态 mock 设备表，1 设备 = 1 模型画像；
- :class:`CloudModelExecutor`：调真实云侧 API 跑一次 chat completion；
- :class:`CloudRemoteChannel`：把 ``device_id`` 映射回画像 id 后调
  :class:`CloudModelExecutor`（M1 不真跨设备，只走云 API）。

关键点：

- **真实 API，严禁 mock**：``CloudModelExecutor`` 默认用
  :class:`scoring_pipeline.OpenAIApiClient`（key 走 :func:`config.load_secrets`）；
- **单测注入 fake**：executor / channel 的 client / executor 均可注入，单测注入 fake、
  其余逻辑真跑；只验「控制流正确性」，不验「设备选择/跨设备」语义（M3 真机才验）；
- **超时即失败**：真实调用超时/异常按 ``ApiResult.status != "ok"`` 抛
  :class:`ModelExecutionError`，不自动重试（不重复付费）。
"""

from __future__ import annotations

from typing import Any

import config
from interfaces import CallFailure, Context, InferenceResult, ModelExecutor
from interfaces.device_state import DeviceState, NetworkInfo
from scoring_pipeline import ApiClient, DEFAULT_TIMEOUT_S, OpenAIApiClient

# ---------------------------------------------------------------- 静态设备表

# 设备 id → 模型画像 id（M1 设备 1:1 绑定一个云模型画像；M3 才真跨设备）。
DEVICE_MODELS: dict[str, str] = {
    "device-weak": "model:qwen2.5-7b:v1",
    "device-medium": "model:qwen2.5-32b:v1",
    "device-strong": "model:deepseek-v4.1-flash:v1",
}

# 每台设备的瞬态 mock 值（在线；内存/电量/温度/网络/负载填合理占位值，
# 只供实例选择层可用性过滤走控制流，不作设备选择语义验收）。
_DEVICE_TELEMETRY: dict[str, dict[str, Any]] = {
    "device-weak": {
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 38.0,
        "network": NetworkInfo(network_type="WiFi", bandwidth_mbps=100.0, signal_strength=0.8),
        "load": 0.3,
    },
    "device-medium": {
        "memory_available_gb": 32.0,
        "battery_pct": 72.0,
        "temperature_c": 41.0,
        "network": NetworkInfo(network_type="WiFi", bandwidth_mbps=300.0, signal_strength=0.9),
        "load": 0.5,
    },
    "device-strong": {
        "memory_available_gb": 64.0,
        "battery_pct": 90.0,
        "temperature_c": 45.0,
        "network": NetworkInfo(network_type="5G", bandwidth_mbps=500.0, signal_strength=0.95),
        "load": 0.6,
    },
}


def _build_static_devices() -> tuple[DeviceState, ...]:
    """按 ``DEVICE_MODELS`` 组装静态设备表（每设备在线、部署对应画像、模型空闲）。"""
    states: list[DeviceState] = []
    for device_id, model_id in DEVICE_MODELS.items():
        tele = _DEVICE_TELEMETRY[device_id]
        states.append(
            DeviceState(
                device_id=device_id,
                online=True,
                memory_available_gb=tele["memory_available_gb"],
                battery_pct=tele["battery_pct"],
                temperature_c=tele["temperature_c"],
                network=tele["network"],
                load=tele["load"],
                deployed_models=(model_id,),
                model_busy={model_id: False},
            )
        )
    return tuple(states)


_STATIC_DEVICES: tuple[DeviceState, ...] = _build_static_devices()


class StaticDeviceRegistry:
    """M1 ``DeviceRegistry`` 模拟器：静态 mock 设备表。

    每台设备在线、部署一个模型画像（``deployed_models`` 只含对应 id）、模型空闲。
    每次 ``query()`` 返回一份新的 ``list``（设备本身不可变，但列表调用方可改，
    不共享可变引用）。M1 无真机，``discover()`` 与 ``query()`` 同义（静态表）。
    """

    def query(self) -> list[DeviceState]:
        return list(_STATIC_DEVICES)

    def discover(self) -> list[DeviceState]:
        # M1 静态表：无真机发现，直接返回同一批设备（满足扩展后的 DeviceRegistry 契约）。
        return list(_STATIC_DEVICES)


# ---------------------------------------------------------------- 异常

class ModelExecutionError(CallFailure):
    """模型调用失败（超时/网络/鉴权/解析等，``status != "ok"``）。

    携带 ``status`` / ``latency_ms`` / ``detail``，供 agent 捕获后回实例选择层
    换下一个可用实例（§3.2 调用失败 → 换机）。
    """

    def __init__(self, model_id: str, status: str, latency_ms: float, detail: str = "") -> None:
        self.model_id = model_id
        self.status = status
        self.latency_ms = latency_ms
        self.detail = detail
        super().__init__(
            f"模型 {model_id} 调用失败（{status}，{latency_ms:.1f}ms）：{detail}"
        )


class UnknownDeviceError(KeyError):
    """``device_id`` 不在静态设备表里（映射失败）。"""

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        super().__init__(f"未知设备：{device_id}")


# ---------------------------------------------------------------- 上下文 → 消息

def _ctx_to_messages(ctx: Context) -> list[dict[str, str]]:
    """M1 上下文是已组装好的文本，包成单条 user 消息喂给 chat completion。"""
    return [{"role": "user", "content": ctx}]


# ---------------------------------------------------------------- ModelExecutor

class CloudModelExecutor:
    """M1 ``ModelExecutor`` 模拟器：调真实云侧 API。

    用 ``scoring_pipeline.OpenAIApiClient``（按画像 endpoint 选 baseURL + key）跑一次
    chat completion，返回 ``(output, latency_ms)``。``client`` 可注入 fake 供单测；
    ``client=None`` 时惰性构建真实客户端（真正要跑 API 才读密钥）。
    """

    def __init__(self, client: ApiClient | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self._client = client
        self._timeout = timeout

    def _ensure_client(self) -> ApiClient:
        if self._client is None:
            # 惰性构建：只在真正执行真实 API 时才读 ~/.agentrouter/secrets.json。
            self._client = OpenAIApiClient(config.load_secrets(), timeout=self._timeout)
        return self._client

    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        result = self._ensure_client().complete(model_id, _ctx_to_messages(ctx))
        if result.status != "ok":
            raise ModelExecutionError(
                model_id, result.status, result.latency_ms, result.error or ""
            )
        return (result.raw_output, result.latency_ms)


# ---------------------------------------------------------------- RemoteChannel

class CloudRemoteChannel:
    """M1 ``RemoteChannel`` 模拟器：跨设备调模型 → 云侧 API。

    M1 不真跨设备：把 ``device_id`` 映射回其部署的画像 id（``DEVICE_MODELS``），
    再交给 :class:`CloudModelExecutor` 走云 API。实例选择层返回 ``(画像id, 设备id)``，
    M1 设备 1:1 绑定画像、映射回的 id 与传入 ``model_id`` 相同；这里以映射结果为准
    （M3 真跨设备时才区分两者）。``executor`` 可注入 fake 供单测。
    """

    def __init__(self, executor: ModelExecutor | None = None) -> None:
        self._executor = executor if executor is not None else CloudModelExecutor()

    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        mapped = DEVICE_MODELS.get(device_id)
        if mapped is None:
            raise UnknownDeviceError(device_id)
        return self._executor.execute(mapped, ctx)
