"""⑥a KV 迁移四段骨架：序列化 / 传输 / 反序列化 / 续算 的可 mock 接口 + 数据类型。

对应 M3-⑥a（`docs/M3缺口审视报告与工单拆分.md` §3.4）：跨设备切模型的 KV cache 迁移
（`docs/M3-详细设计.md` §2⑤，M1 只做算法验证/成本模型，真机传输留到 M3）。四段各成可
mock 组件，**严禁 import 真机 / 星闪 SDK / 锁库 / torch**——本模块只定义类型契约 +
纯编排逻辑（对齐判定 + 四段流水），单测注入 fake 验证控制流。

四段（与三接口同层，只定义协议、不做真机实现）：

- **序列化** :class:`KVSerializer`：源模型 KV cache dump → ``(KVMetadata, KVPayload)``；
- **传输**   :class:`KVTransport`：复用 :class:`interfaces.RemoteChannel` 把序列化 KV
  搬到目标设备（**只搬字节 + 元数据，不感知模型结构**；真机星闪与内存 mock 介质互换
  不改上层）；
- **反序列化** :class:`KVDeserializer`：payload + 元数据 → 注入目标模型，返回续算句柄；
- **续算**   :class:`KVResumer`：从注入后的 KV 句柄继续 decode，产出首个 token 时延
  （TTFT）。

诚实红线（AGENTS.md「严禁 mock 伪造达标」）：KV cache 与模型架构强绑定（层数 / 头数 /
隐维 / tokenizer），**跨模型 KV 迁移非字节直拷**。:func:`check_alignment` 只判「同架构」
才可直接注入；对齐不可行或注入失败时，:func:`migrate_kv` 如实回退「重新 prefill」基线
并标注，**不得用 mock 假装 KV 传输降了 TTFT**。真实口径下跨模型（jiuwen 27B→synco 9B、
synco 0.8B→9B）架构不同，骨架默认走「重新 prefill」基线，与「KV 迁移 vs 重新 prefill」
TTFT 对照测量（M3-⑥b，由 operator 在设备上跑）一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from interfaces.protocols import RemoteChannel

# 抽象句柄：真机实现里是 torch KV cache / 模型内部状态；骨架不 import torch，只透传。
KVCache = Any  # 源模型 dump 前的 KV cache 句柄（序列化段的输入）
ResumedKV = Any  # 反序列化注入目标模型后的续算句柄（续算段的输入）


@dataclass(frozen=True, slots=True)
class KVModelSpec:
    """模型架构绑定（KV 跨模型迁移的强绑定项，对齐判定的输入）。

    层数 / 头数 / 头维 / 隐维 / tokenizer 任一不同都意味着 KV **无法字节直拷**，
    必须投影/对齐或退化为「重新 prefill」。
    """

    model_id: str  # 模型画像 id（model:<名称>:v<版本>）
    num_layers: int  # 层数
    num_heads: int  # 注意力头数
    num_kv_heads: int  # KV 头数（GQA 时可能 < num_heads）
    head_dim: int  # 每头维度
    hidden_dim: int  # 隐维（= num_heads × head_dim）
    dtype: str  # 参数/KV dtype（如 "float16"；不同 dtype 可 cast，非硬阻塞项）
    tokenizer_id: str  # tokenizer 标识（vocab + 编码强绑定）


@dataclass(frozen=True, slots=True)
class KVMetadata:
    """源端 dump 出的 KV cache 元数据（传输层只搬、不解析模型结构）。

    ``payload_size_bytes`` 与 :class:`KVPayload` 字节数对应，用于传输前一致性校验/日志。
    """

    source: KVModelSpec  # 源模型架构绑定（对齐判定用）
    seq_len: int  # 已缓存的 token 数（续算位置绑定）
    token_ids: tuple[int, ...]  # 产生该 KV 的前缀 token id（续算内容绑定）
    payload_format: str  # 序列化格式（如 "safetensors" / "msgpack"）
    payload_size_bytes: int  # payload 字节数


@dataclass(frozen=True, slots=True)
class KVPayload:
    """序列化后的 KV cache 字节（传输层只搬字节，不感知模型结构）。"""

    data: bytes


@dataclass(frozen=True, slots=True)
class KVAlignment:
    """序列化源模型与目标模型的对齐判定结果（诚实红线落点）。"""

    compatible: bool  # True = 同架构可直接注入；False = 回退「重新 prefill」
    reason: str | None = None  # 不兼容时说明哪些强绑定项不一致


@dataclass(frozen=True, slots=True)
class KVResumeOutcome:
    """续算段的产物：解码出的 token 与首个 token 时延（TTFT）。"""

    output_tokens: tuple[int, ...]  # 续算（或重新 prefill 后）解码出的 token
    ttft_ms: float  # 首个 token 时延（ms）


@dataclass(frozen=True, slots=True)
class KVMigrationResult:
    """四段流水整体结果：如实标注走了 KV 迁移还是「重新 prefill」基线。"""

    resumed_from_kv: bool  # True = 真从迁移 KV 续算；False = 回退「重新 prefill」
    ttft_ms: float | None = None  # 有效 TTFT；回退时由「重新 prefill」基线另行测得，可为 None
    output_tokens: tuple[int, ...] = ()  # 续算产物
    reason: str | None = None  # 回退原因（对齐不可行 / 注入失败）

    @property
    def baseline(self) -> str:
        """回填对比表用的基线标签：``kv-migration`` / ``re-prefill``。"""
        return "kv-migration" if self.resumed_from_kv else "re-prefill"


class KVSerializer(Protocol):
    """序列化段：源模型 KV cache → ``(元数据, payload 字节)``。"""

    def serialize(
        self, model_id: str, cache: KVCache, token_ids: tuple[int, ...]
    ) -> tuple[KVMetadata, KVPayload]:
        """从源模型 dump KV cache，产出元数据（含架构绑定）+ 序列化字节。"""
        ...


class KVTransport(Protocol):
    """传输段：复用 :class:`interfaces.RemoteChannel` 把序列化 KV 搬到目标设备。

    只搬字节 + 元数据，**不感知模型结构**；真机星闪与内存 mock 介质互换不改上层。
    """

    def transfer(
        self,
        channel: RemoteChannel,
        target_device_id: str,
        meta: KVMetadata,
        payload: KVPayload,
    ) -> None:
        """把 ``(meta, payload)`` 经 ``channel`` 传给 ``target_device_id``。"""
        ...


class KVDeserializer(Protocol):
    """反序列化段：payload + 元数据 → 注入目标模型，返回续算句柄。

    对齐不可行 / 注入失败返回 ``None``（续算走「重新 prefill」基线），**不伪造注入**。
    """

    def deserialize(
        self, target: KVModelSpec, meta: KVMetadata, payload: KVPayload
    ) -> ResumedKV | None:
        """注入 ``target`` 模型，返回续算句柄；不可注入返回 ``None``。"""
        ...


class KVResumer(Protocol):
    """续算段：从注入后的 KV 句柄继续 decode，产出首个 token 时延（TTFT）。"""

    def resume(self, handle: ResumedKV, max_tokens: int) -> KVResumeOutcome:
        """从 ``handle`` 续算 ``max_tokens`` 个 token，返回输出 + TTFT。"""
        ...


def check_alignment(source: KVModelSpec, target: KVModelSpec) -> KVAlignment:
    """跨模型 KV 迁移可行性判定（诚实红线）。

    只有架构强绑定项（层数 / 头数 / 头维 / 隐维 / tokenizer）完全一致才可直接注入；
    任一不同 → 不可行，以「重新 prefill」为基线，**不得 mock 伪造 KV 降 TTFT**。
    ``dtype`` 可 cast，不列为硬阻塞项。
    """
    mismatches: list[str] = []
    if source.num_layers != target.num_layers:
        mismatches.append(f"层数 {source.num_layers}≠{target.num_layers}")
    if source.num_heads != target.num_heads:
        mismatches.append(f"头数 {source.num_heads}≠{target.num_heads}")
    if source.num_kv_heads != target.num_kv_heads:
        mismatches.append(f"KV 头数 {source.num_kv_heads}≠{target.num_kv_heads}")
    if source.head_dim != target.head_dim:
        mismatches.append(f"头维 {source.head_dim}≠{target.head_dim}")
    if source.hidden_dim != target.hidden_dim:
        mismatches.append(f"隐维 {source.hidden_dim}≠{target.hidden_dim}")
    if source.tokenizer_id != target.tokenizer_id:
        mismatches.append(f"tokenizer {source.tokenizer_id}≠{target.tokenizer_id}")
    if mismatches:
        return KVAlignment(compatible=False, reason="; ".join(mismatches))
    return KVAlignment(compatible=True)


def migrate_kv(
    serializer: KVSerializer,
    transport: KVTransport,
    channel: RemoteChannel,
    deserializer: KVDeserializer,
    resumer: KVResumer,
    source_model_id: str,
    target: KVModelSpec,
    target_device_id: str,
    cache: KVCache,
    token_ids: tuple[int, ...],
    max_tokens: int,
) -> KVMigrationResult:
    """四段流水骨架：序列化 → (对齐判定) → 传输 → 反序列化 → 续算。

    控制流：

    1. 序列化段 dump 源模型 KV → ``(meta, payload)``；
    2. 诚实红线：:func:`check_alignment` 判源/目标架构是否一致，**不可行则直接回退
       「重新 prefill」基线并标注，不搬字节、不伪造续算**；
    3. 传输段复用 ``channel``（:class:`interfaces.RemoteChannel`）把 ``(meta, payload)``
       搬到 ``target_device_id``；
    4. 反序列化段注入目标模型；注入失败（``None``）同样回退「重新 prefill」；
    5. 续算段从注入句柄续算，产出 TTFT 与输出 token，标注 ``kv-migration``。
    """
    meta, payload = serializer.serialize(source_model_id, cache, token_ids)

    alignment = check_alignment(meta.source, target)
    if not alignment.compatible:
        return KVMigrationResult(
            resumed_from_kv=False,
            reason=alignment.reason,
        )

    transport.transfer(channel, target_device_id, meta, payload)

    handle = deserializer.deserialize(target, meta, payload)
    if handle is None:
        return KVMigrationResult(
            resumed_from_kv=False,
            reason="反序列化注入失败",
        )

    outcome = resumer.resume(handle, max_tokens)
    return KVMigrationResult(
        resumed_from_kv=True,
        ttft_ms=outcome.ttft_ms,
        output_tokens=outcome.output_tokens,
    )


__all__ = [
    "KVCache",
    "ResumedKV",
    "KVModelSpec",
    "KVMetadata",
    "KVPayload",
    "KVAlignment",
    "KVResumeOutcome",
    "KVMigrationResult",
    "KVSerializer",
    "KVTransport",
    "KVDeserializer",
    "KVResumer",
    "check_alignment",
    "migrate_kv",
]