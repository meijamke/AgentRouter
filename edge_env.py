"""M3-① 端侧小模型部署：``ModelExecutor`` / ``RemoteChannel`` 的端侧实现（docs/M3-详细设计.md §2①、§5③）。

M3 把 M1 的「云侧大模型 API」换成「端侧本地小模型」。本模块给出 M1 三接口里
``ModelExecutor`` 的端侧实现，并把 device-weak/medium/strong 各绑定到**自己的**本地推理端点
（per-device ``base_url + model_id``，见 :data:`EDGE_DEVICES` / :func:`edge_devices`）：

- :class:`LocalApiClient`：OpenAI-compatible 本地推理客户端（Ollama / llama.cpp server / vLLM），
  ``base_url`` 指向端侧推理端点，本地模型名直接当 ``model=`` 传给 chat completion；
- :class:`EdgeModelExecutor`：``ModelExecutor`` 端侧实现，真实跑本地小模型（``base_url``
  绑定每设备端点）；
- :class:`EdgeRemoteChannel`：``RemoteChannel`` 端侧实现，把 ``device_id`` 解析到该设备的
  ``base_url + model_id``（1 设备 = 1 本地可推理端点），再交 :class:`EdgeModelExecutor`
  跑本地推理。

关键点：

- **真实再推理，严禁 mock**：本地模型由端侧推理服务（Ollama / vLLM 等）真实拉起，
  :class:`LocalApiClient` 走各设备的本地 OpenAI 兼容端点；
- **per-device 端点**：三档端侧设备各绑定一个 ``base_url + model_id``（弱 Qwen3.5-0.8B-4bit /
  中 Qwen3.5-9B-4bit / 强 Qwen3.8-27B-4bit，真机 IP 仅作默认值），端点/模型名可用
  ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` / ``AGENTROUTER_EDGE_MODEL_<TIER>`` 覆盖，
  不硬编码 IP；
- **不新写路由逻辑**：本模块只实现 ``ModelExecutor`` / ``RemoteChannel``，路由器与
  agent 的纯逻辑（InstanceSelector / Agent）复用 M1，不改；
- **超时即失败**：本地 CPU 推理比云 API 慢，默认超时放宽到 :data:`EDGE_TIMEOUT_S`；
  超时/异常按 ``ApiResult.status != "ok"`` 抛 :class:`device_env.ModelExecutionError`，
  不自动重试；
- **单测注入 fake**：:class:`EdgeModelExecutor` 的 ``client``、:class:`EdgeRemoteChannel`
  的 ``executor`` 均可注入，单测只验「控制流正确性」，不碰网络/真实模型。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from openai import APITimeoutError, OpenAI

import config
from interfaces import (
    Context,
    InferenceResult,
    ModelExecutionError,
    ModelExecutor,
    RemoteChannel,
    UnknownDeviceError,
)
from scoring_pipeline import ApiClient, ApiResult, ctx_to_messages, usage_tokens

# ---------------------------------------------------------------- 端侧端点配置

# 端侧推理端点 base_url（Ollama 的 OpenAI 兼容端点）。是**本地地址、非密钥**，
# 可用环境变量覆盖（与 scoring_pipeline.AGENTROUTER_RUNS_PATH 同款惯例）。
EDGE_ENDPOINT_ENV = "AGENTROUTER_EDGE_BASE_URL"
DEFAULT_EDGE_BASE_URL = "http://127.0.0.1:11434/v1"

# 端侧本地推理默认超时（秒）：本地 CPU 推理比云 API 慢，放宽到 120s（AGENTS.md §4.6）。
EDGE_TIMEOUT_S = 120.0

# 单次本地推理默认最大生成 token 数：小模型在 CPU 上可能啰嗦不收尾，限长保证真实延迟有界。
EDGE_MAX_TOKENS = 512

# 本地端点无需鉴权；OpenAI SDK 要求非空 ``api_key``，这里给占位值（**非密钥**，Ollama 忽略）。
_EDGE_API_KEY = "local"


def edge_base_url() -> str:
    """端侧推理端点 base_url：默认本机 Ollama，可用 ``AGENTROUTER_EDGE_BASE_URL`` 覆盖。"""
    return os.environ.get(EDGE_ENDPOINT_ENV, DEFAULT_EDGE_BASE_URL).rstrip("/")


# ---------------------------------------------------------------- 每设备端点配置


@dataclass(frozen=True, slots=True)
class EdgeDevice:
    """一台端侧设备的本地推理目标（per-device 端点 + 模型，对齐 real_latency.LatencyDevice）。

    - ``tier``：档位（weak / medium / strong）；
    - ``device_id``：逻辑设备 id（device-weak / device-medium / device-strong，星闪组网互认身份）；
    - ``base_url``：该设备本地 OpenAI 兼容推理端点（含 ``/v1``）；非密钥，可用环境变量覆盖；
    - ``model_id``：该设备真实部署的本地模型名（真机异构档，非 M3-① 的 ``qwen3:0.6b`` 占位）；
    - ``profile_id``：该设备服务的 router 画像 id（回填目标，即 ``config.MODEL_TIERS[tier].id``）。
    """

    tier: str  # weak / medium / strong
    device_id: str
    base_url: str
    model_id: str
    profile_id: str


# 三档端侧设备注册表（device_id → 每设备本地推理目标；docs/M3缺口审视报告与工单拆分.md §2）。
# 真机 IP 仅作默认值：weak/medium 共置 synco（192.168.3.4），strong 在 jiuwen（192.168.3.5）；
# 端点/模型名可用 ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` / ``AGENTROUTER_EDGE_MODEL_<TIER>`` 覆盖
# （见 :func:`edge_devices`），不硬编码 IP。
EDGE_DEVICES: dict[str, EdgeDevice] = {
    "device-weak": EdgeDevice(
        "weak",
        "device-weak",
        "http://192.168.3.4:8091/v1",
        "Qwen3.5-0.8B-4bit",
        config.MODEL_TIERS["weak"].id,
    ),
    "device-medium": EdgeDevice(
        "medium",
        "device-medium",
        "http://192.168.3.4:8090/v1",
        "Qwen3.5-9B-4bit",
        config.MODEL_TIERS["medium"].id,
    ),
    "device-strong": EdgeDevice(
        "strong",
        "device-strong",
        "http://192.168.3.5:8081/v1",
        "Qwen3.8-27B-4bit",
        config.MODEL_TIERS["strong"].id,
    ),
}


def _edge_env_for(field: str, tier: str, default: str) -> str:
    """读 ``AGENTROUTER_EDGE_<FIELD>_<TIER>`` 覆盖（端点/模型名非密钥，可用环境变量覆盖）。"""
    return os.environ.get(f"AGENTROUTER_EDGE_{field}_{tier.upper()}", default)


def edge_devices() -> dict[str, EdgeDevice]:
    """返回三档端侧设备（应用环境变量覆盖后的端点/模型名）。

    操作者真机端点/模型名不同时，用 ``AGENTROUTER_EDGE_BASE_URL_<TIER>`` /
    ``AGENTROUTER_EDGE_MODEL_<TIER>`` 覆盖，不必改代码。
    """
    out: dict[str, EdgeDevice] = {}
    for device_id, device in EDGE_DEVICES.items():
        out[device_id] = EdgeDevice(
            tier=device.tier,
            device_id=device.device_id,
            base_url=_edge_env_for("BASE_URL", device.tier, device.base_url).rstrip("/"),
            model_id=_edge_env_for("MODEL", device.tier, device.model_id),
            profile_id=device.profile_id,
        )
    return out


# device_id → 本地模型名（**默认值**，由 :data:`EDGE_DEVICES` 派生；环境变量覆盖见
# :func:`edge_devices`）。保留此便捷映射供只读展示/断言，不参与端点解析。
EDGE_DEVICE_MODELS: dict[str, str] = {
    device_id: device.model_id for device_id, device in EDGE_DEVICES.items()
}


# ---------------------------------------------------------------- 本地推理客户端

class LocalApiClient:
    """OpenAI-compatible 本地推理客户端（Ollama / llama.cpp server / vLLM 等）。

    只依赖 ``base_url``，把 ``model_id`` 当成本地模型名直接传给 chat completion。
    真实跑本地模型；单测注入 fake 走控制流（不碰网络）。
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = EDGE_TIMEOUT_S,
        max_tokens: int = EDGE_MAX_TOKENS,
    ) -> None:
        self.base_url = (base_url or edge_base_url()).rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=_EDGE_API_KEY,
            timeout=timeout,
            max_retries=0,  # 超时即失败，不自动重试（避免无谓占用本地推理端点）。
        )

    def complete(self, model_id: str, messages: Sequence[Mapping[str, Any]]) -> ApiResult:
        """本地跑一次 chat completion，返回结构化的 ``ApiResult``（复用 scoring_pipeline）。"""
        start = time.perf_counter()

        def _elapsed() -> float:
            return (time.perf_counter() - start) * 1000.0

        try:
            response = self._client.chat.completions.create(
                model=model_id,
                messages=list(messages),
                max_tokens=self.max_tokens,
            )
            latency = _elapsed()
            if not response.choices:
                return ApiResult(status="error", latency_ms=latency, error="empty choices")

            choice = response.choices[0]
            message = choice.message
            # 不同 openai SDK 版本/网关对 usage 字段命名不一，这里都兼容（与 scoring_pipeline 同款）。
            input_tokens, output_tokens = usage_tokens(response.usage)

            return ApiResult(
                status="ok",
                raw_output=getattr(message, "content", None) or "",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency,
                finish_reason=choice.finish_reason,
            )
        except APITimeoutError as exc:  # 超时即失败（默认 120s）
            return ApiResult(status="timeout", latency_ms=_elapsed(), error=str(exc)[:500])
        except Exception as exc:  # noqa: BLE001 - 本地端点未起/模型未拉取/解析错误统一记 error
            return ApiResult(status="error", latency_ms=_elapsed(), error=str(exc)[:500])


# ---------------------------------------------------------------- ModelExecutor（端侧）

class EdgeModelExecutor:
    """M3 ``ModelExecutor`` 端侧实现：真实跑本地小模型。

    把 ``model_id``（本地模型名）交给 :class:`LocalApiClient` 跑一次 chat completion，
    返回 ``(输出文本, 延迟 ms)``。``base_url`` 指定该执行器绑定的端侧推理端点（每设备
    一个）；None 时回退到 :func:`edge_base_url`（全局默认）。``client`` 可注入 fake 供
    单测；``client=None`` 时惰性构建真实本地客户端（真正要跑本地推理才读端点配置）。
    """

    def __init__(
        self,
        client: ApiClient | None = None,
        timeout: float = EDGE_TIMEOUT_S,
        base_url: str | None = None,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._base_url = base_url

    def _ensure_client(self) -> ApiClient:
        if self._client is None:
            self._client = LocalApiClient(base_url=self._base_url, timeout=self._timeout)
        return self._client

    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        result = self._ensure_client().complete(model_id, ctx_to_messages(ctx))
        if result.status != "ok":
            raise ModelExecutionError(
                model_id, result.status, result.latency_ms, result.error or ""
            )
        return (result.raw_output, result.latency_ms)


# ---------------------------------------------------------------- RemoteChannel（端侧）

class EdgeRemoteChannel:
    """M3 ``RemoteChannel`` 端侧实现：把 ``device_id`` 绑定到其本地推理端点 + 模型。

    1 设备 = 1 本地可推理端点（:func:`edge_devices` 把 device_id 解析到 per-device
    ``base_url + model_id``），再交 :class:`EdgeModelExecutor` 跑本地推理。传入的
    ``model_id``（router 首选画像 id）在 M3-① 不参与重映射——端侧以 device→本地模型绑定为准
    （M3-③ 再 reconcile router 画像与端侧模型的对应关系），与 M1 ``CloudRemoteChannel`` 的
    「device_id 映射回模型」一致。``executor`` 可注入 fake 供单测；None 时按设备惰性构建
    绑定该设备端点的真实 :class:`EdgeModelExecutor`（逐设备传入 ``base_url``）。
    """

    def __init__(self, executor: ModelExecutor | None = None) -> None:
        self._executor = executor  # 注入的共享 executor（单测 fake）；None 时按设备惰性构建
        self._device_executors: dict[str, ModelExecutor] = {}

    def _executor_for(self, device: EdgeDevice) -> ModelExecutor:
        if self._executor is not None:
            return self._executor
        executor = self._device_executors.get(device.device_id)
        if executor is None:
            executor = EdgeModelExecutor(base_url=device.base_url)
            self._device_executors[device.device_id] = executor
        return executor

    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        device = edge_devices().get(device_id)
        if device is None:
            raise UnknownDeviceError(device_id)
        return self._executor_for(device).execute(device.model_id, ctx)
