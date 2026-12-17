"""M3-⑤ 真机延迟体系：本地推理延迟 + 星闪传输延迟的测量 + config tps 回填（docs/M3-详细设计.md §2⑤、§5⑤）。

M1 用云侧大模型 API，延迟是网络主导的（2~23s），测不出真实「质量-延迟帕累托」。M3 把延迟换成：

- **本地推理延迟**：三档端侧模型（weak/medium/strong）在本机端点上真实推理，实测
  input/output token/s（多次采样取中位数/均值）；
- **星闪传输延迟**：设备间（jiuwen↔synco）直连往返时延 RTT（历史滑动平均）。

本模块只提供「测量 + 回填」脚本与逻辑；**真实测量由操作者在设备上跑**（探针脚本
``probe_device_latency.py``），星闪硬件仍走 M3-② 的可 mock 接口
（:class:`mesh_env.InMemorySparkLinkRadio`），真射频测速留操作者。

分层：

- :data:`LATENCY_DEVICES` / :func:`latency_devices`：三档真实端侧设备的测量目标
  （设备 id + 本地模型名 + 端点 + 服务的 router 画像 id），端点/模型名可用环境变量覆盖；
- :class:`InferenceLatencySample` / :class:`TpsSummary`：一次 / 汇总的本地推理吞吐；
- :class:`LocalLatencySampler`：两阶段测吞吐——输入阶段 ``max_tokens=1`` 让延迟由 prefill
  主导，输出阶段 ``max_tokens=K`` 扣掉 prefill 估算（用输入阶段测得的 input_tps）得到
  decode 速度；``client_factory`` 可注入 fake 供单测；
- :class:`RttSample` / :class:`RttSummary` / :class:`SlidingRttWindow`：星闪 RTT 观测 +
  历史滑动平均；
- :class:`RttMeasurer`：在星闪 radio 之上发 ping/echo 测 RTT（复用 mesh_env 的认证/发现/
  链路原语），``build_rtt_responder`` / ``build_rtt_measurer`` 组装 mock 两端；
- 回填：:func:`aggregate_tps` / :func:`build_backfill_payload` / :func:`write_backfill_json` /
  :func:`load_backfill_json` / :func:`render_config_snippet`。

红线（诚实报告）：本地推理吞吐**真实跑**本地模型（不 mock 结果）；星闪 RTT 走 M3-② 组网
控制流（mock 介质里 RTT≈0，真射频由操作者在真机上测）；回填把实测值写成 config 常量/JSON
供路由排序（V 的时延项 ``input_tokens/input_tps + output_tokens/output_tps``，见
:func:`train.compute_delay`，tps 由本工单回填实测值）。**实测 + 回填由操作者执行**，
本模块只给脚本与逻辑，不伪造达标。
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import config
from common import default_cache_path
from device_env import UnknownDeviceError
from edge_env import LocalApiClient
from interfaces import (
    LINK_RECV_TIMEOUT_MS,
    DeviceState,
    LinkState,
    NetworkInfo,
    SparkLinkRadio,
)
from mesh_env import (
    AuthenticationError,
    InMemorySparkLinkRadio,
    LinkLostError,
    MeshAuthenticator,
    MeshDeviceRegistry,
    SparkLinkMedium,
)
from scoring_pipeline import ApiResult

# ---------------------------------------------------------------- 测量目标（三档真实端侧）

# 输入吞吐测词的「预填充正文」：足够长让 max_tokens=1 时延迟由 prefill 主导。
_PREFILL_FILLER = "星闪（NearLink）是近距离无线通信技术，用于设备间低时延直连与本地推理路由。"
# 输入阶段 prompt（长正文 + 只输出一个字，抑制生成，突出 prefill）。
INPUT_PROBE: str = "请逐字阅读以下正文，最后只输出一个字「好」：" + _PREFILL_FILLER * 30
# 输出阶段 prompt（短 prompt，让 max_tokens=K 时延迟由 decode 主导）。
OUTPUT_PROBE: str = "请连续输出一段不低于一百字的技术说明，主题：低时延模型路由。"

# 采样轮数（多次采样取中位数/均值）；输出阶段最大生成 token 数。
DEFAULT_ROUNDS = 5
OUTPUT_MAX_TOKENS = 128

# 本地推理测量超时（秒）：真机 27B 级模型输出 128 token 可能较慢，比 EDGE_TIMEOUT_S 放宽。
MEASURE_TIMEOUT_S = 300.0

# 星闪 RTT 默认测回数与历史滑动窗口长度。
DEFAULT_RTT_ROUNDS = 20
DEFAULT_RTT_WINDOW = 100


class LatencyMeasurementError(RuntimeError):
    """本地推理吞吐测量失败（端点不可达 / 模型未拉取 / token 或延迟非法）。"""


@dataclass(frozen=True, slots=True)
class LatencyDevice:
    """一台真实端侧设备的测量目标。

    - ``device_id``：物理设备 id（jiuwen / synco，星闪组网里互认的身份）；
    - ``base_url``：本地 OpenAI 兼容推理端点（含 ``/v1``）；非密钥，可用环境变量覆盖；
    - ``model_id``：该设备真实部署的本地模型名（真机异构档，非 M3-① 的 ``qwen3:0.6b`` 占位）；
    - ``profile_id``：该设备服务的 router 画像 id（回填目标，即 config.MODEL_TIERS[tier].id）。
    """

    tier: str  # weak / medium / strong
    device_id: str
    base_url: str
    model_id: str
    profile_id: str


# 三档真实端侧设备的测量目标（docs/M3-详细设计 §2① 的异构档位 + issue #69 的真机端点）：
# - weak = Qwen3.5-0.8B-4bit @ 192.168.3.4:8091（与 medium 共置 synco）；
# - medium = Qwen3.5-9B-4bit @ 192.168.3.4:8090（synco）；
# - strong = Qwen3.8-27B-4bit @ 192.168.3.5:8081（jiuwen）。
# 星闪直连测量的一对设备即 jiuwen（strong 所在）↔ synco（medium/weak 所在）。
LATENCY_DEVICES: dict[str, LatencyDevice] = {
    "weak": LatencyDevice(
        "weak",
        "synco",
        "http://192.168.3.4:8091/v1",
        "Qwen3.5-0.8B-4bit",
        config.MODEL_TIERS["weak"].id,
    ),
    "medium": LatencyDevice(
        "medium",
        "synco",
        "http://192.168.3.4:8090/v1",
        "Qwen3.5-9B-4bit",
        config.MODEL_TIERS["medium"].id,
    ),
    "strong": LatencyDevice(
        "strong",
        "jiuwen",
        "http://192.168.3.5:8081/v1",
        "Qwen3.8-27B-4bit",
        config.MODEL_TIERS["strong"].id,
    ),
}


def _env_for(tier: str, field: str, default: str) -> str:
    """读 ``AGENTROUTER_LATENCY_<FIELD>_<TIER>`` 覆盖（端点/模型名非密钥，可用环境变量覆盖）。"""
    return os.environ.get(f"AGENTROUTER_LATENCY_{field}_{tier.upper()}", default)


def latency_devices() -> dict[str, LatencyDevice]:
    """返回三档测量目标（应用环境变量覆盖后的端点/模型名）。

    操作者真机端点不同时，用 ``AGENTROUTER_LATENCY_BASE_URL_<TIER>`` /
    ``AGENTROUTER_LATENCY_MODEL_<TIER>`` 覆盖，不必改代码。
    """
    out: dict[str, LatencyDevice] = {}
    for tier, device in LATENCY_DEVICES.items():
        out[tier] = LatencyDevice(
            tier=tier,
            device_id=device.device_id,
            base_url=_env_for(tier, "BASE_URL", device.base_url).rstrip("/"),
            model_id=_env_for(tier, "MODEL", device.model_id),
            profile_id=device.profile_id,
        )
    return out


# ---------------------------------------------------------------- 吞吐换算（纯逻辑）

def input_tps_from_run(input_tokens: int, latency_ms: float) -> float:
    """输入吞吐 = ``input_tokens / 延迟秒``（``max_tokens=1`` 时延迟主要由 prefill 主导）。"""
    if latency_ms <= 0 or input_tokens <= 0:
        return 0.0
    return input_tokens / (latency_ms / 1000.0)


def prefill_estimate_ms(input_tokens: int, input_tps: float) -> float:
    """用输入阶段实测 input_tps 估算输出阶段的 prefill 时间（ms）。"""
    if input_tps <= 0 or input_tokens <= 0:
        return 0.0
    return input_tokens / input_tps * 1000.0


def output_tps_from_run(output_tokens: int, total_ms: float, prefill_ms: float) -> float:
    """输出吞吐 = ``output_tokens / 解码秒``；解码秒 = 总延迟 − prefill 估算。"""
    decode_ms = total_ms - prefill_ms
    if decode_ms <= 0 or output_tokens <= 0:
        return 0.0
    return output_tokens / (decode_ms / 1000.0)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: Sequence[float]) -> float:
    """中位数（偶数个取中间两数的均值）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


# ---------------------------------------------------------------- 本地推理吞吐测量

@dataclass(frozen=True, slots=True)
class InferenceLatencySample:
    """一次（一轮）本地推理吞吐测量：输入阶段 + 输出阶段各一组 tps。"""

    tier: str
    device_id: str
    model_id: str  # 本地服务端模型名
    profile_id: str  # 该档服务的 router 画像 id（回填目标）
    input_tokens: int
    input_tps: float
    output_tokens: int
    output_tps: float
    timestamp: float


@dataclass(frozen=True, slots=True)
class TpsSummary:
    """一档本地推理吞吐的汇总（多次采样取中位数/均值）。"""

    tier: str
    profile_id: str
    n_samples: int
    input_tps_median: float
    input_tps_mean: float
    output_tps_median: float
    output_tps_mean: float


class LatencyClient(Protocol):
    """可 mock 的本地推理客户端：``complete`` 返回结构化 ``ApiResult``（复用 M3-① 语义）。"""

    def complete(self, model_id: str, messages: Sequence[Mapping[str, Any]]) -> ApiResult:
        """对本地模型跑一次 chat completion。"""


def default_client_factory(base_url: str, max_tokens: int) -> LatencyClient:
    """默认用 M3-① 的 :class:`edge_env.LocalApiClient` 真实跑本地模型（OpenAI 兼容端点）。"""
    return LocalApiClient(base_url=base_url, max_tokens=max_tokens, timeout=MEASURE_TIMEOUT_S)


def _messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


class LocalLatencySampler:
    """两阶段本地推理吞吐测量：输入阶段（``max_tokens=1``）+ 输出阶段（``max_tokens=K``）。

    ``client_factory(base_url, max_tokens)`` 每次按阶段构造对应 ``max_tokens`` 的客户端——
    输入阶段 ``1``、输出阶段 ``output_max_tokens``，可注入 fake 供单测（不碰真实端点）。
    """

    def __init__(
        self,
        client_factory: Callable[[str, int], LatencyClient],
        *,
        rounds: int = DEFAULT_ROUNDS,
        input_probe: str = INPUT_PROBE,
        output_probe: str = OUTPUT_PROBE,
        output_max_tokens: int = OUTPUT_MAX_TOKENS,
    ) -> None:
        self._factory = client_factory
        self._rounds = rounds
        self._input_probe = input_probe
        self._output_probe = output_probe
        self._output_max_tokens = output_max_tokens

    def sample_tier(self, device: LatencyDevice) -> list[InferenceLatencySample]:
        """对一台设备跑 ``rounds`` 轮两阶段测量，返回每轮一个样本；失败抛
        :class:`LatencyMeasurementError`（不静默跳过、不 mock）。"""
        input_client = self._factory(device.base_url, 1)
        output_client = self._factory(device.base_url, self._output_max_tokens)
        samples: list[InferenceLatencySample] = []
        for _ in range(self._rounds):
            in_result = input_client.complete(device.model_id, _messages(self._input_probe))
            if in_result.status != "ok":
                raise LatencyMeasurementError(
                    f"{device.tier} 输入阶段失败：{in_result.error or in_result.status}"
                )
            input_tps = input_tps_from_run(in_result.input_tokens, in_result.latency_ms)
            if input_tps <= 0:
                raise LatencyMeasurementError(
                    f"{device.tier} 输入阶段 token/延迟非法（tokens={in_result.input_tokens}, "
                    f"latency={in_result.latency_ms}ms）"
                )

            out_result = output_client.complete(device.model_id, _messages(self._output_probe))
            if out_result.status != "ok":
                raise LatencyMeasurementError(
                    f"{device.tier} 输出阶段失败：{out_result.error or out_result.status}"
                )
            output_tps = output_tps_from_run(
                out_result.output_tokens,
                out_result.latency_ms,
                prefill_estimate_ms(out_result.input_tokens, input_tps),
            )
            if output_tps <= 0:
                raise LatencyMeasurementError(
                    f"{device.tier} 输出阶段 token/延迟非法（tokens={out_result.output_tokens}, "
                    f"latency={out_result.latency_ms}ms）"
                )

            samples.append(
                InferenceLatencySample(
                    tier=device.tier,
                    device_id=device.device_id,
                    model_id=device.model_id,
                    profile_id=device.profile_id,
                    input_tokens=in_result.input_tokens,
                    input_tps=input_tps,
                    output_tokens=out_result.output_tokens,
                    output_tps=output_tps,
                    timestamp=time.monotonic(),
                )
            )
        return samples

    def measure(self, devices: Mapping[str, LatencyDevice]) -> dict[str, list[InferenceLatencySample]]:
        """对多台设备各跑 ``rounds`` 轮，返回 ``tier → 样本列表``。"""
        return {tier: self.sample_tier(device) for tier, device in devices.items()}


def aggregate_tps(samples: Sequence[InferenceLatencySample]) -> TpsSummary:
    """汇总一档的多次吞吐采样（样本 tier/profile_id 须一致），取输入/输出 tps 的中位数与均值。"""
    if not samples:
        raise ValueError("空样本无法汇总")
    if len({s.tier for s in samples}) != 1 or len({s.profile_id for s in samples}) != 1:
        raise ValueError("样本 tier/profile_id 不一致")
    input_values = [s.input_tps for s in samples]
    output_values = [s.output_tps for s in samples]
    return TpsSummary(
        tier=samples[0].tier,
        profile_id=samples[0].profile_id,
        n_samples=len(samples),
        input_tps_median=_median(input_values),
        input_tps_mean=_mean(input_values),
        output_tps_median=_median(output_values),
        output_tps_mean=_mean(output_values),
    )


def aggregate_tps_by_tier(
    samples_by_tier: Mapping[str, Sequence[InferenceLatencySample]],
) -> dict[str, TpsSummary]:
    """各档分别汇总：``tier → TpsSummary``。"""
    return {tier: aggregate_tps(samples) for tier, samples in samples_by_tier.items()}


# ---------------------------------------------------------------- 星闪传输延迟（RTT）

# ping/pong 载荷魔数：区分 RTT 探针与 mesh_env 的推理直连请求，避免误解析。
_PING_MAGIC = b"agentrouter-rtt-ping:"
_PONG_MAGIC = b"agentrouter-rtt-pong:"


def _encode_ping(nonce: bytes) -> bytes:
    return _PING_MAGIC + nonce


def _encode_pong(nonce: bytes) -> bytes:
    return _PONG_MAGIC + nonce


def _decode_ping(payload: bytes) -> bytes:
    if not payload.startswith(_PING_MAGIC):
        raise ValueError("非 RTT ping 载荷")
    return payload[len(_PING_MAGIC):]


def _decode_pong(payload: bytes, nonce: bytes) -> None:
    """校验 pong 载荷与发出去的 nonce 一致；不一致抛 :class:`ValueError`。"""
    if payload != _encode_pong(nonce):
        raise ValueError("RTT pong 载荷校验失败")


def _rtt_echo_handler(payload: bytes) -> bytes:
    """应答端 RTT 处理器：解码 ping nonce 原样封成 pong 回传（真机 serve() 循环里同款逻辑）。"""
    nonce = _decode_ping(payload)
    return _encode_pong(nonce)


def register_rtt_echo(radio: SparkLinkRadio) -> None:
    """在星闪 radio 上注册 RTT echo 处理器（mock 介质同步调用；真硬件由节点 serve() 循环替代）。"""
    register = getattr(radio, "register_handler", None)
    if register is not None:
        register(_rtt_echo_handler)


@dataclass(frozen=True, slots=True)
class RttSample:
    """一次星闪往返时延观测。"""

    initiator: str
    responder: str
    rtt_ms: float
    timestamp: float


@dataclass(frozen=True, slots=True)
class RttSummary:
    """星闪 RTT 采样汇总（历史滑动平均 + 中位数/最新值）。"""

    initiator: str
    responder: str
    n_samples: int
    latest_ms: float
    mean_ms: float
    median_ms: float


class SlidingRttWindow:
    """星闪 RTT 历史滑动窗口：只保留最近 ``maxlen`` 个观测，出 :meth:`mean` 历史滑动平均。"""

    def __init__(self, maxlen: int = DEFAULT_RTT_WINDOW) -> None:
        self._window: deque[float] = deque(maxlen=maxlen)

    def add(self, rtt_ms: float) -> None:
        self._window.append(float(rtt_ms))

    @property
    def count(self) -> int:
        return len(self._window)

    def latest(self) -> float | None:
        return self._window[-1] if self._window else None

    def mean(self) -> float:
        return _mean(self._window)

    def median(self) -> float:
        return _median(self._window)

    def values(self) -> tuple[float, ...]:
        return tuple(self._window)


def summarize_rtt(samples: Sequence[RttSample]) -> RttSummary:
    """汇总一组 RTT 观测（至少一个样本）。"""
    if not samples:
        raise ValueError("空 RTT 样本无法汇总")
    values = [s.rtt_ms for s in samples]
    return RttSummary(
        initiator=samples[0].initiator,
        responder=samples[0].responder,
        n_samples=len(values),
        latest_ms=values[-1],
        mean_ms=_mean(values),
        median_ms=_median(values),
    )


class RttMeasurer:
    """星闪 RTT 测量器：在星闪 radio 上发 ping/echo 测一次往返时延（复用 mesh_env 原语）。

    控制流：确保对端已发现 → 认证（未认证则握手）→ 建链 → 发 ping → 收 pong 计时 → 校验
    nonce。不做断连重试（测量不串接重试时延）。``radio`` 走 mock 介质时 RTT≈0；真硬件换上
    结构一致的 radio 即可实测（见 :func:`build_rtt_measurer`）。
    """

    def __init__(
        self,
        radio: SparkLinkRadio,
        auth: MeshAuthenticator,
        registry: MeshDeviceRegistry,
        device_id: str,
    ) -> None:
        self._radio = radio
        self._auth = auth
        self._registry = registry
        self._device_id = device_id
        self._links: dict[str, str] = {}

    def discover(self) -> list[DeviceState]:
        """星闪扫描邻居（先发现，再 ping）。"""
        return self._registry.discover()

    def _is_discovered(self, device_id: str) -> bool:
        return any(s.device_id == device_id for s in self._registry.query())

    def _ensure_authenticated(self, device_id: str) -> None:
        if self._auth.is_authenticated(device_id):
            return
        if not self._auth.authenticate(device_id):
            raise AuthenticationError(device_id)

    def _ensure_link(self, device_id: str) -> str:
        link = self._links.get(device_id)
        if link is None or self._radio.state(link) is LinkState.LOST:
            self._links[device_id] = self._radio.open_link(device_id)
        return self._links[device_id]

    def ping_once(self, peer_id: str) -> float:
        """对已发现的 ``peer_id`` 测一次 RTT（毫秒）；未发现 / 认证失败 / 载荷不符则抛异常。"""
        if not self._is_discovered(peer_id):
            raise UnknownDeviceError(peer_id)
        self._ensure_authenticated(peer_id)
        link = self._ensure_link(peer_id)
        nonce = secrets.token_bytes(16)
        start = time.perf_counter()
        self._radio.send(link, _encode_ping(nonce))
        try:
            raw = self._radio.recv(link, timeout_ms=LINK_RECV_TIMEOUT_MS)
        except (TimeoutError, ConnectionError) as exc:
            # pong 超时/断连：链路不可用，抛 LinkLostError 交由上层断连恢复重试，
            # 而不是无限阻塞（真硬件 pong 丢失时会卡死，m15）。
            raise LinkLostError(link) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _decode_pong(raw, nonce)
        return elapsed_ms

    def measure(self, peer_id: str, rounds: int = DEFAULT_RTT_ROUNDS) -> list[RttSample]:
        """对 ``peer_id`` 连测 ``rounds`` 次 RTT，返回观测列表。"""
        samples: list[RttSample] = []
        for _ in range(rounds):
            samples.append(
                RttSample(
                    initiator=self._device_id,
                    responder=peer_id,
                    rtt_ms=self.ping_once(peer_id),
                    timestamp=time.monotonic(),
                )
            )
        return samples


def build_rtt_responder(device_id: str, medium: SparkLinkMedium) -> InMemorySparkLinkRadio:
    """组装一台 RTT 应答端（mock 星闪）：广播自身 + 注册 ping echo 处理器。"""
    radio = InMemorySparkLinkRadio(device_id, medium)
    register_rtt_echo(radio)
    radio.advertise(
        DeviceState(
            device_id=device_id,
            online=True,
            memory_available_gb=8.0,
            battery_pct=80.0,
            temperature_c=40.0,
            network=NetworkInfo("sparklink", 20.0, 0.9),
            load=0.4,
            deployed_models=(),
            model_busy={},
        )
    )
    return radio


def build_rtt_measurer(device_id: str, medium: SparkLinkMedium) -> RttMeasurer:
    """组装一台 RTT 发起端（mock 星闪）：绑定介质 + 认证/发现，返回 :class:`RttMeasurer`。"""
    radio = InMemorySparkLinkRadio(device_id, medium)
    return RttMeasurer(radio, MeshAuthenticator(radio), MeshDeviceRegistry(radio), device_id)


# ---------------------------------------------------------------- 回填 config tps 参考

# 回填 JSON 默认落盘路径（仓库外，不进 git；可被 AGENTROUTER_LATENCY_BACKFILL_PATH 覆盖）。
LATENCY_BACKFILL_ENV = "AGENTROUTER_LATENCY_BACKFILL_PATH"


def default_backfill_path() -> Path:
    """``latency_backfill.json`` 默认路径：环境变量 或 ``~/.cache/agentrouter/latency_backfill.json``。"""
    return default_cache_path(LATENCY_BACKFILL_ENV, "latency_backfill.json")


def build_backfill_payload(
    tps_summaries: Mapping[str, TpsSummary],
    rtt_summaries: Mapping[str, RttSummary],
) -> dict[str, Any]:
    """组装回填 payload：``{"tps": {profile_id: {input_tps, output_tps}}, "rtt": {peer: {...}}}``。

    tps 取各档 ``input_tps_median`` / ``output_tps_median``（路由排序用，见
    :func:`router.profile_features` / :func:`train.compute_delay`）；rtt 取滑动平均与中位数。
    """
    tps: dict[str, dict[str, Any]] = {}
    for summary in tps_summaries.values():
        tps[summary.profile_id] = {
            "input_tps": round(summary.input_tps_median, 3),
            "output_tps": round(summary.output_tps_median, 3),
            "n_samples": int(summary.n_samples),
        }
    rtt: dict[str, dict[str, Any]] = {}
    for summary in rtt_summaries.values():
        peer = f"{summary.initiator}-{summary.responder}"
        rtt[peer] = {
            "sliding_mean_ms": round(summary.mean_ms, 3),
            "median_ms": round(summary.median_ms, 3),
            "latest_ms": round(summary.latest_ms, 3),
            "n_samples": int(summary.n_samples),
        }
    return {"tps": tps, "rtt": rtt}


def write_backfill_json(path: Path | str, payload: Mapping[str, Any]) -> Path:
    """把回填 payload 写成 JSON 文件（含 tps 与星闪 RTT 参考值）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def load_backfill_json(path: Path | str) -> dict[str, Any]:
    """读取回填 JSON 文件；缺失视为空 payload（首次测量前无回填，不抛错）。"""
    path = Path(path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def render_config_snippet(payload: Mapping[str, Any]) -> str:
    """把回填 payload 渲染成一段「config tps 参考」注释，供操作者回填 ``config.py`` 三档画像。

    只生成**参考文本**，不自动改 ``config.py``（等价替换三档画像的 ``input_tps`` /
    ``output_tps`` 由操作者确认后手动执行）；星闪 RTT 作为常量化参考一并列出。
    """
    lines = ["# M3-⑤ 真机实测回填（probe_device_latency.py 生成）——替换 config.py 三档画像占位 tps"]
    for profile_id, entry in sorted((payload.get("tps") or {}).items()):
        lines.append(
            f"#   {profile_id}: input_tps={entry.get('input_tps', float('nan'))} "
            f"output_tps={entry.get('output_tps', float('nan'))}"
            f" (n={int(entry.get('n_samples', 0))})"
        )
    for peer, entry in sorted((payload.get("rtt") or {}).items()):
        lines.append(
            f"#   星闪 RTT {peer}: sliding_mean={entry.get('sliding_mean_ms', float('nan'))}ms "
            f"median={entry.get('median_ms', float('nan'))}ms (n={int(entry.get('n_samples', 0))})"
        )
    return "\n".join(lines)


__all__ = [
    "INPUT_PROBE",
    "OUTPUT_PROBE",
    "DEFAULT_ROUNDS",
    "OUTPUT_MAX_TOKENS",
    "MEASURE_TIMEOUT_S",
    "DEFAULT_RTT_ROUNDS",
    "DEFAULT_RTT_WINDOW",
    "LatencyMeasurementError",
    "LatencyDevice",
    "LATENCY_DEVICES",
    "latency_devices",
    "input_tps_from_run",
    "prefill_estimate_ms",
    "output_tps_from_run",
    "InferenceLatencySample",
    "TpsSummary",
    "LatencyClient",
    "default_client_factory",
    "LocalLatencySampler",
    "aggregate_tps",
    "aggregate_tps_by_tier",
    "RttSample",
    "RttSummary",
    "SlidingRttWindow",
    "summarize_rtt",
    "RttMeasurer",
    "register_rtt_echo",
    "build_rtt_responder",
    "build_rtt_measurer",
    "LATENCY_BACKFILL_ENV",
    "default_backfill_path",
    "build_backfill_payload",
    "write_backfill_json",
    "load_backfill_json",
    "render_config_snippet",
]