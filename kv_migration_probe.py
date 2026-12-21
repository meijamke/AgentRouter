"""M3-⑥b KV 迁移测量探针的业务逻辑（probe 编排与业务分层，`probe_kv_migration.py` 只做薄编排）。

对应 `docs/M3缺口审视报告与工单拆分.md` §3.4：跨设备（jiuwen 27B → synco 9B）与同设备
（synco 0.8B → 9B）两份「KV 迁移 vs 重新 prefill」TTFT 对照。复用 `interfaces.kv_migration`
四段骨架（:func:`migrate_kv` + :func:`check_alignment`）：

- **对齐判定复用骨架**：跨模型（27B→9B、0.8B→9B）架构强绑定项（层数/头数/隐维/tokenizer）
  不同 → :func:`check_alignment` 判不兼容 → :func:`migrate_kv` 在传输前如实回退「重新
  prefill」基线，**不 mock 伪造 KV 降 TTFT**（诚实红线）；
- **「重新 prefill」TTFT 实测**：在目标设备的真实本地推理端点上跑 ``max_tokens=1`` 的补全
  （单 token 生成的延迟由 prefill 主导，口径同 `real_latency` 输入阶段）取多轮中位数；
- **真实 KV 传输/反序列化/续算由 operator 真机接入**：本模块只声明控制流，不 import
  torch / 星闪锁库；probe 内的传输/反序列化/续算三段是「probe 专用占位」，对齐不兼容时
  :func:`migrate_kv` 在传输前即回退、永不触发它们，若意外触发则如实抛
  :class:`NotImplementedError`，绝不伪造续算 TTFT。

分层：

- :data:`KV_MODEL_SPECS` / :class:`KVProbeScenario` / :data:`DEFAULT_SCENARIOS`：三档端侧
  模型的 KV 架构声明 + 两份对照场景（跨设备 / 同设备）；
- :class:`KVProbeRunner`：跑一份场景（骨架编排 + re-prefill 实测），``client_factory`` 与
  ``devices`` 均可注入 fake 供单测，不碰网络；
- :class:`KVProbeRow` / :func:`render_kv_table`：结果行 + 「KV 迁移 vs 重新 prefill」对比表。

端点/模型名可注入：复用 `real_latency.latency_devices()`（物理设备 id jiuwen/synco，端点/
模型名用 ``AGENTROUTER_LATENCY_BASE_URL_<TIER>`` / ``AGENTROUTER_LATENCY_MODEL_<TIER>`` 覆盖，
真机 IP 仅作默认值，不硬编码）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from edge_env import LocalApiClient
from interfaces.kv_migration import (
    KVCache,
    KVMetadata,
    KVMigrationResult,
    KVModelSpec,
    KVPayload,
    migrate_kv,
)
from real_latency import DEFAULT_ROUNDS, LatencyClient, LatencyDevice, latency_devices
from scoring_pipeline import ApiResult

# 待迁移 / 需重新 prefill 的前缀正文（代表 source 已 decode 的多轮 agent 上下文）。
# 足够长让 max_tokens=1 时延迟由 prefill 主导（口径同 real_latency.INPUT_PROBE）。
_PREFIX_FILLER = "星闪（NearLink）是近距离无线通信技术，用于设备间低时延直连与本地推理路由。"
KV_PROBE_PREFIX: str = (
    "以下是已在前序设备上完成的对话前缀，请基于它继续：" + _PREFIX_FILLER * 30 + "现在请只输出一个字「好」表示已就绪。"
)

# 「重新 prefill」基线测量（本地推理，max_tokens=1）超时（秒）：比 EDGE_TIMEOUT_S 同档。
KV_PREFILL_TIMEOUT_S = 120.0


def default_kv_client_factory(base_url: str, max_tokens: int) -> LatencyClient:
    """默认用 :class:`edge_env.LocalApiClient` 真实跑目标设备的本地推理端点。"""
    return LocalApiClient(base_url=base_url, max_tokens=max_tokens, timeout=KV_PREFILL_TIMEOUT_S)


# ---------------------------------------------------------------- 三档模型 KV 架构声明

# 三档端侧模型的 KV 架构声明（KVModelSpec）。字段是 KV 迁移的对齐强绑定项（层数/头数/头维/
# 隐维/tokenizer），按 Qwen3 家族扩展口径声明（27B≈64 层 / 9B≈36 层 / 0.8B≈28 层）；operator
# 真机可用 `ollama show <model>` / 模型 config.json 校准后覆盖这里。三档参数量相差 3×~33×，
# 架构不可能字节对齐，跨模型判定结论与具体层数取值无关，但真机层数应以实际 config 校准。
KV_MODEL_SPECS: dict[str, KVModelSpec] = {
    "strong": KVModelSpec(
        model_id="Qwen3.8-27B-4bit",
        num_layers=64,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=5120,
        dtype="float16",
        tokenizer_id="qwen3",
    ),
    "medium": KVModelSpec(
        model_id="Qwen3.5-9B-4bit",
        num_layers=36,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=4096,
        dtype="float16",
        tokenizer_id="qwen3",
    ),
    "weak": KVModelSpec(
        model_id="Qwen3.5-0.8B-4bit",
        num_layers=28,
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        hidden_dim=2048,
        dtype="float16",
        tokenizer_id="qwen3",
    ),
}


# ---------------------------------------------------------------- 场景与结果

@dataclass(frozen=True, slots=True)
class KVProbeScenario:
    """一份「KV 迁移 vs 重新 prefill」对照场景（源档 → 目标档）。

    - ``source_tier`` / ``target_tier``：档位（weak/medium/strong），按
      `real_latency.latency_devices()` 解析到物理设备（jiuwen/synco）+ 端点 + 模型名；
    - ``cross_device``：声明是否跨物理设备（strong@jiuwen ↔ medium@synco 跨设备；
      weak/medium 共置 synco 同设备），用于对照说明与自检。
    """

    label: str
    source_tier: str
    target_tier: str
    cross_device: bool


# 两份对照场景（docs/M3缺口审视报告与工单拆分.md §3.4 / docs/M3-工单-2设备版.md M3-⑧）：
# ① 跨设备 jiuwen(27B) → synco(9B)；② 同设备 synco(0.8B) → 9B。
DEFAULT_SCENARIOS: tuple[KVProbeScenario, ...] = (
    KVProbeScenario("跨设备 jiuwen 27B → synco 9B", "strong", "medium", True),
    KVProbeScenario("同设备 synco 0.8B → 9B", "weak", "medium", False),
)


@dataclass(frozen=True, slots=True)
class KVProbeRow:
    """一份场景的结果行：KV 迁移侧（骨架判定）+ 重新 prefill 侧（真实实测）。"""

    scenario: str
    source_device: str
    source_model: str
    target_device: str
    target_model: str
    cross_device: bool
    kv_ttft_ms: float | None  # KV 迁移 TTFT；None = 不可行（对齐不兼容，未实现）
    kv_note: str  # 不可行原因（check_alignment reason）/ 其它说明
    re_prefill_ttft_ms: float | None  # 实测重新 prefill TTFT；None = 测量失败
    re_prefill_note: str
    baseline: str  # "kv-migration" / "re-prefill"（KVMigrationResult.baseline）


# ---------------------------------------------------------------- 四段骨架的 probe 侧注入

class _DeclaredSerializer:
    """probe 的「声明」序列化段：只产出对齐判定所需的 source 架构元数据。

    真实 KV dump（torch cache → 字节）由 operator 真机接入；probe 不 import torch、不伪造
    payload。对齐不兼容时 :func:`migrate_kv` 在传输前即回退，payload 永不被搬、续算永不被
    触发，故空 payload 安全。
    """

    def __init__(self, source: KVModelSpec, token_ids: tuple[int, ...] = ()) -> None:
        self._source = source
        self._token_ids = token_ids

    def serialize(self, model_id: str, cache: KVCache, token_ids: tuple[int, ...]) -> tuple[KVMetadata, KVPayload]:
        del model_id, cache, token_ids  # 真实 KV 从 operator 真机模型 dump；probe 只声明架构绑定
        return (
            KVMetadata(
                source=self._source,
                seq_len=len(self._token_ids),
                token_ids=self._token_ids,
                payload_format="declared",
                payload_size_bytes=0,
            ),
            KVPayload(data=b""),
        )


class _ProbeOnlyStage:
    """传输/反序列化/续算三段在 probe 内的占位：真实实现由 operator 真机接入。

    三段只在 :func:`migrate_kv` 对齐可行时被调用；两份对照的跨模型架构均不兼容，对齐判定
    即回退，故这三段永不应在 probe 内触发。若意外触发，如实抛 :class:`NotImplementedError`
    而非伪造结果（诚实红线）。
    """

    def transfer(self, *args, **kwargs) -> None:
        raise NotImplementedError("probe 不测真实 KV 传输：真机传输段由 operator 接入")

    def deserialize(self, *args, **kwargs):
        raise NotImplementedError("probe 不测真实 KV 反序列化：真机反序列化段由 operator 接入")

    def resume(self, *args, **kwargs):
        raise NotImplementedError("probe 不测真实 KV 续算：真机续算段由 operator 接入")


class _ProbeOnlyChannel:
    """结构性满足 :class:`interfaces.RemoteChannel`；KV 传输不该触发模型推理 call。"""

    def call(self, device_id: str, model_id: str, ctx: str):
        raise AssertionError("KV 传输复用 RemoteChannel 搬字节，不应触发模型推理 call")


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


# ---------------------------------------------------------------- runner

class KVProbeRunner:
    """跑「KV 迁移 vs 重新 prefill」对照：骨架对齐判定 + 目标设备 re-prefill 实测。

    ``client_factory(base_url, max_tokens)`` 构造目标设备本地推理客户端（默认真实跑，
    单测注入 fake）；``devices`` 为 ``tier → LatencyDevice`` 解析表（默认
    `real_latency.latency_devices()`，端点/模型名 env 可注入）。``rounds`` 为 re-prefill
    采样轮数（取中位数）。
    """

    def __init__(
        self,
        client_factory: Callable[[str, int], LatencyClient] | None = None,
        *,
        devices: Mapping[str, LatencyDevice] | None = None,
        prefix: str = KV_PROBE_PREFIX,
        rounds: int = DEFAULT_ROUNDS,
    ) -> None:
        self._factory = client_factory or default_kv_client_factory
        self._devices = devices if devices is not None else latency_devices()
        self._prefix = prefix
        self._rounds = rounds

    def _measure_re_prefill_ttft(self, device: LatencyDevice) -> tuple[float | None, str]:
        """目标设备真实推理测「重新 prefill」TTFT（``max_tokens=1``，延迟由 prefill 主导）。

        失败（端点不可达/模型未拉取）如实返回 None + 失败原因，不静默跳过、不 mock。
        """
        client = self._factory(device.base_url, 1)
        latencies: list[float] = []
        input_tokens: list[float] = []
        for _ in range(self._rounds):
            result = client.complete(device.model_id, [{"role": "user", "content": self._prefix}])
            if result.status != "ok":
                return None, f"端点测量失败：{result.error or result.status}"
            latencies.append(result.latency_ms)
            input_tokens.append(float(result.input_tokens))
        median_ms = _median(latencies)
        median_tokens = int(_median(input_tokens))
        return median_ms, f"{self._rounds} 轮中位（max_tokens=1，输入约 {median_tokens} tokens，时长≈prefill+首 token）"

    def run_scenario(self, scenario: KVProbeScenario) -> KVProbeRow:
        src_dev = self._devices[scenario.source_tier]
        tgt_dev = self._devices[scenario.target_tier]
        source_spec = KV_MODEL_SPECS[scenario.source_tier]
        target_spec = KV_MODEL_SPECS[scenario.target_tier]

        # 1. 复用四段骨架做对齐判定：跨模型架构不兼容 → migrate_kv 在传输前回退 re-prefill。
        migration: KVMigrationResult = migrate_kv(
            serializer=_DeclaredSerializer(source_spec),
            transport=_ProbeOnlyStage(),
            channel=_ProbeOnlyChannel(),
            deserializer=_ProbeOnlyStage(),
            resumer=_ProbeOnlyStage(),
            source_model_id=source_spec.model_id,
            target=target_spec,
            target_device_id=tgt_dev.device_id,
            cache=object(),  # 真实 KV cache 句柄由 operator 真机提供；probe 只声明对齐判定
            token_ids=(),
            max_tokens=1,
        )

        # 2. 「重新 prefill」基线 TTFT：目标设备真实推理实测。
        re_prefill_ttft_ms, re_prefill_note = self._measure_re_prefill_ttft(tgt_dev)

        return KVProbeRow(
            scenario=scenario.label,
            source_device=src_dev.device_id,
            source_model=src_dev.model_id,
            target_device=tgt_dev.device_id,
            target_model=tgt_dev.model_id,
            cross_device=(src_dev.device_id != tgt_dev.device_id),
            kv_ttft_ms=migration.ttft_ms,
            kv_note=migration.reason or "",
            re_prefill_ttft_ms=re_prefill_ttft_ms,
            re_prefill_note=re_prefill_note,
            baseline=migration.baseline,
        )

    def run(self, scenarios: Sequence[KVProbeScenario] | None = None) -> list[KVProbeRow]:
        """跑（默认两份）对照场景，返回结果行列表。"""
        return [self.run_scenario(s) for s in (scenarios if scenarios is not None else DEFAULT_SCENARIOS)]


# ---------------------------------------------------------------- 对比表渲染

def render_kv_table(rows: Sequence[KVProbeRow]) -> str:
    """把结果行渲染成「KV 迁移 vs 重新 prefill」TTFT 对比表（纯文本，供 operator 读）。"""
    header = ("场景", "源模型@设备", "目标模型@设备", "KV 迁移 TTFT", "重新 prefill TTFT", "基线")
    lines = [" | ".join(header), " | ".join("-" * max(2, len(h)) for h in header)]
    for r in rows:
        kv = "不可行" if r.kv_ttft_ms is None else f"{r.kv_ttft_ms:.1f}ms"
        if r.kv_ttft_ms is None and r.kv_note:
            kv = f"不可行（{r.kv_note}）"
        re_p = "测量失败" if r.re_prefill_ttft_ms is None else f"{r.re_prefill_ttft_ms:.1f}ms"
        lines.append(
            " | ".join(
                (
                    r.scenario,
                    f"{r.source_model}@{r.source_device}",
                    f"{r.target_model}@{r.target_device}",
                    kv,
                    re_p,
                    r.baseline,
                )
            )
        )
    return "\n".join(lines)


__all__ = [
    "KV_PROBE_PREFIX",
    "KV_PREFILL_TIMEOUT_S",
    "default_kv_client_factory",
    "KV_MODEL_SPECS",
    "KVProbeScenario",
    "DEFAULT_SCENARIOS",
    "KVProbeRow",
    "KVProbeRunner",
    "render_kv_table",
]