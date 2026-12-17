"""M3-① 端侧小模型部署：``ModelExecutor`` / ``RemoteChannel`` 的端侧实现（docs/M3-详细设计.md §2①、§5③）。

M3 把 M1 的「云侧大模型 API」换成「端侧本地小模型」。本模块给出 M1 三接口里
``ModelExecutor`` 的端侧实现，并把 device-weak/medium/strong 各绑定到一个本地可推理端点：

- :class:`LocalApiClient`：OpenAI-compatible 本地推理客户端（Ollama / llama.cpp server / vLLM），
  ``base_url`` 指向端侧推理端点，本地模型名直接当 ``model=`` 传给 chat completion；
- :class:`EdgeModelExecutor`：``ModelExecutor`` 端侧实现，真实跑本地小模型；
- :class:`EdgeRemoteChannel`：``RemoteChannel`` 端侧实现，把 ``device_id`` 绑定到本地模型
  （1 设备 = 1 本地可推理端点），再交 :class:`EdgeModelExecutor` 跑本地推理。

关键点：

- **真实再推理，严禁 mock**：本地模型由 Ollama 真实拉起（本机已拉取 ``qwen3:0.6b``），
  :class:`LocalApiClient` 走 ``http://127.0.0.1:11434/v1``（Ollama 的 OpenAI 兼容端点）；
- **三档退化 + 小参数代替**（M3-① 先验部署骨架）：device-weak/medium/strong 都先降档到
  已拉取的 ``qwen3:0.6b``（0.5B~1.5B 手表档，M3-详细设计 §2①）；真实异构档位
  （手机 3~8B / 平板 14~32B / PC 32~72B）在后续真机步骤按设备替换，改
  :data:`EDGE_DEVICE_MODELS` 即可，代码骨架不变；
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
from typing import Any, Mapping, Sequence

from openai import APITimeoutError, OpenAI

from device_env import ModelExecutionError, UnknownDeviceError
from interfaces import Context, InferenceResult, ModelExecutor, RemoteChannel
from scoring_pipeline import ApiClient, ApiResult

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


# ---------------------------------------------------------------- 设备 → 本地模型绑定

# device_id → 本地模型名（M3-详细设计 §2① 三档退化到端侧小模型）。
#
# M3-① 只验「部署骨架 + 本地推理通路」，故三档先统一降档到本机已拉取的 ``qwen3:0.6b``
# （0.5B~1.5B 手表档；M1 的 7B/32B/671B 云画像在此退化为同一本地小模型，即「降档代理」）。
# 真实异构档位（弱 0.5~1.5B / 中 3~8B / 强 14~32B）在后续真机步骤按设备替换模型名即可。
EDGE_DEVICE_MODELS: dict[str, str] = {
    "device-weak": "qwen3:0.6b",
    "device-medium": "qwen3:0.6b",
    "device-strong": "qwen3:0.6b",
}


def _ctx_to_messages(ctx: Context) -> list[dict[str, str]]:
    """端侧上下文是已组装好的文本，包成单条 user 消息喂给 chat completion（与 M1 一致）。"""
    return [{"role": "user", "content": ctx}]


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
            # 不同 openai SDK 版本/网关对 usage 字段命名不一，这里都兼容。
            usage = response.usage
            input_tokens = 0
            output_tokens = 0
            if usage:
                # 用 is None 判断而非 `or`：0 是合法 token 数，`or` 会短路到 fallback。
                input_tokens = getattr(usage, "input_tokens", None)
                if input_tokens is None:
                    input_tokens = getattr(usage, "prompt_tokens", None)
                if input_tokens is None:
                    input_tokens = 0
                output_tokens = getattr(usage, "output_tokens", None)
                if output_tokens is None:
                    output_tokens = getattr(usage, "completion_tokens", None)
                if output_tokens is None:
                    output_tokens = 0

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

    把 ``model_id``（本地模型名，如 ``qwen3:0.6b``）交给 :class:`LocalApiClient` 跑一次
    chat completion，返回 ``(输出文本, 延迟 ms)``。``client`` 可注入 fake 供单测；
    ``client=None`` 时惰性构建真实本地客户端（真正要跑本地推理才读端点配置）。
    """

    def __init__(self, client: ApiClient | None = None, timeout: float = EDGE_TIMEOUT_S) -> None:
        self._client = client
        self._timeout = timeout

    def _ensure_client(self) -> ApiClient:
        if self._client is None:
            self._client = LocalApiClient(timeout=self._timeout)
        return self._client

    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        result = self._ensure_client().complete(model_id, _ctx_to_messages(ctx))
        if result.status != "ok":
            raise ModelExecutionError(
                model_id, result.status, result.latency_ms, result.error or ""
            )
        return (result.raw_output, result.latency_ms)


# ---------------------------------------------------------------- RemoteChannel（端侧）

class EdgeRemoteChannel:
    """M3 ``RemoteChannel`` 端侧实现：把 ``device_id`` 绑定到本地模型。

    1 设备 = 1 本地可推理端点（:data:`EDGE_DEVICE_MODELS` 把 device_id 映射到本地模型名），
    再交 :class:`EdgeModelExecutor` 跑本地推理。传入的 ``model_id``（router 首选画像 id）
    在 M3-① 不参与重映射——端侧以 device→本地模型绑定为准（M3-③ 再 reconcile router 画像
    与端侧模型的对应关系），与 M1 ``CloudRemoteChannel`` 的「device_id 映射回模型」一致。
    ``executor`` 可注入 fake 供单测。
    """

    def __init__(self, executor: ModelExecutor | None = None) -> None:
        self._executor = executor if executor is not None else EdgeModelExecutor()

    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        local_model = EDGE_DEVICE_MODELS.get(device_id)
        if local_model is None:
            raise UnknownDeviceError(device_id)
        return self._executor.execute(local_model, ctx)
