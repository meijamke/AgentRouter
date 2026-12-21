"""⑥a KV 迁移四段骨架的单测。

验证：
1. 数据类型清晰 + 不可变（KVModelSpec / KVMetadata / KVPayload / …）；
2. 四段是 typing.Protocol、方法签名类型注解完整，传输段 contract 显式复用
   ``RemoteChannel``；
3. :func:`check_alignment` 只判「同架构」（层数/头数/头维/隐维/tokenizer）才可直接注入，
   dtype 可 cast 不作硬阻塞——诚实红线：跨模型 KV 非字节直拷；
4. :func:`migrate_kv` 四段流水控制流（注入 fake 验顺序）：序列化 → 对齐判定 →
   传输（复用注入的 RemoteChannel）→ 反序列化 → 续算；对齐不可行 / 注入失败如实回退
   「重新 prefill」基线，**不伪造续算**。
"""

from __future__ import annotations

import typing
from dataclasses import FrozenInstanceError
from typing import Protocol

import pytest

from interfaces import (
    KVAlignment,
    KVDeserializer,
    KVMetadata,
    KVMigrationResult,
    KVModelSpec,
    KVPayload,
    KVResumeOutcome,
    KVResumer,
    KVSerializer,
    KVTransport,
    RemoteChannel,
    check_alignment,
    migrate_kv,
)


# ---------------------------------------------------------------- 样本数据


def _spec(**overrides) -> KVModelSpec:
    base = {
        "model_id": "model:qwen3-8b:v1",
        "num_layers": 32,
        "num_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "hidden_dim": 4096,
        "dtype": "float16",
        "tokenizer_id": "qwen3",
    }
    base.update(overrides)
    return KVModelSpec(**base)


def _meta(source: KVModelSpec | None = None, **overrides) -> KVMetadata:
    base = {
        "source": source or _spec(),
        "seq_len": 10,
        "token_ids": tuple(range(10)),
        "payload_format": "safetensors",
        "payload_size_bytes": 4,
    }
    base.update(overrides)
    return KVMetadata(**base)


def _payload(data: bytes = b"kv!!") -> KVPayload:
    return KVPayload(data=data)


# ---------------------------------------------------------------- 数据类型


def test_kv_model_spec_fields_and_frozen():
    s = _spec()
    assert s.model_id == "model:qwen3-8b:v1"
    assert s.num_layers == 32
    assert s.num_heads == 32
    assert s.num_kv_heads == 8
    assert s.head_dim == 128
    assert s.hidden_dim == 4096
    assert s.dtype == "float16"
    assert s.tokenizer_id == "qwen3"
    with pytest.raises(FrozenInstanceError):
        s.num_layers = 28  # type: ignore[misc]


def test_kv_metadata_fields_and_frozen():
    m = _meta()
    assert m.source.model_id == "model:qwen3-8b:v1"
    assert m.seq_len == 10
    assert m.token_ids == tuple(range(10))
    with pytest.raises(FrozenInstanceError):
        m.seq_len = 11  # type: ignore[misc]


def test_kv_payload_holds_bytes():
    assert _payload().data == b"kv!!"


def test_migration_result_baseline_property():
    ok = KVMigrationResult(resumed_from_kv=True, ttft_ms=12.0)
    assert ok.baseline == "kv-migration"
    fallback = KVMigrationResult(resumed_from_kv=False, reason="层数 32≠28")
    assert fallback.baseline == "re-prefill"
    assert fallback.ttft_ms is None


# ---------------------------------------------------------------- 四段是 Protocol
#                                                                  且传输段复用 RemoteChannel


def test_four_stages_are_protocols():
    assert issubclass(KVSerializer, Protocol)
    assert issubclass(KVTransport, Protocol)
    assert issubclass(KVDeserializer, Protocol)
    assert issubclass(KVResumer, Protocol)
    for name in ("serialize",):
        assert callable(getattr(KVSerializer, name)), name
    assert callable(KVTransport.transfer)
    assert callable(KVDeserializer.deserialize)
    assert callable(KVResumer.resume)


def test_transport_transfer_contract_reuses_remote_channel():
    # 传输段方法签名显式以 interfaces.RemoteChannel 为通道参数 ——「传输复用 RemoteChannel」。
    hints = typing.get_type_hints(KVTransport.transfer)
    assert hints["channel"] is RemoteChannel
    assert hints["target_device_id"] is str


def test_serializer_serialize_signature():
    hints = typing.get_type_hints(KVSerializer.serialize)
    assert hints["model_id"] is str
    assert hints["return"] == tuple[KVMetadata, KVPayload]


# ---------------------------------------------------------------- check_alignment（诚实红线）


def test_alignment_compatible_when_architecture_identical():
    # 架构一致（仅 model_id 不同，如不同微调的同结构模型）→ 可直接注入。
    src = _spec(model_id="model:qwen3-8b:v1")
    tgt = _spec(model_id="model:qwen3-8b-awq:v1")
    assert check_alignment(src, tgt) == KVAlignment(compatible=True)


def test_alignment_incompatible_when_layers_differ():
    src = _spec(num_layers=32)
    tgt = _spec(num_layers=28)
    result = check_alignment(src, tgt)
    assert result.compatible is False
    assert "层数 32≠28" in (result.reason or "")


def test_alignment_incompatible_reports_all_mismatches():
    src = _spec(num_layers=32, num_heads=32, hidden_dim=4096, tokenizer_id="qwen3")
    tgt = _spec(num_layers=28, num_heads=28, hidden_dim=3584, tokenizer_id="qwen3.5")
    result = check_alignment(src, tgt)
    assert result.compatible is False
    reason = result.reason or ""
    for needle in ("层数 32≠28", "头数 32≠28", "隐维 4096≠3584", "tokenizer qwen3≠qwen3.5"):
        assert needle in reason


def test_alignment_ignores_dtype_only_difference():
    # dtype 差异可 cast，不作硬阻塞（诚实但不过度保守）。
    src = _spec(dtype="float16")
    tgt = _spec(dtype="bfloat16")
    assert check_alignment(src, tgt).compatible is True


# ---------------------------------------------------------------- migrate_kv 控制流


class _Calls:
    def __init__(self) -> None:
        self.items: list[tuple] = []


class _FakeSerializer:
    def __init__(self, calls: _Calls, meta: KVMetadata, payload: KVPayload) -> None:
        self._calls = calls
        self._meta = meta
        self._payload = payload

    def serialize(self, model_id: str, cache, token_ids) -> tuple[KVMetadata, KVPayload]:
        self._calls.items.append(("serialize", model_id))
        return self._meta, self._payload


class _FakeTransport:
    def __init__(self, calls: _Calls) -> None:
        self._calls = calls
        self.received: tuple | None = None

    def transfer(self, channel, target_device_id, meta, payload) -> None:
        self._calls.items.append(("transfer", target_device_id))
        self.received = (channel, target_device_id, meta, payload)


class _FakeDeserializer:
    def __init__(self, calls: _Calls, handle) -> None:
        self._calls = calls
        self._handle = handle

    def deserialize(self, target, meta, payload):
        self._calls.items.append(("deserialize", target.model_id))
        return self._handle


class _FakeResumer:
    def __init__(self, calls: _Calls, outcome: KVResumeOutcome) -> None:
        self._calls = calls
        self._outcome = outcome
        self.last_max_tokens: int | None = None

    def resume(self, handle, max_tokens: int) -> KVResumeOutcome:
        self._calls.items.append(("resume", max_tokens))
        self.last_max_tokens = max_tokens
        return self._outcome


class _FakeChannel:
    """结构性满足 RemoteChannel；若被误当成模型推理通道调用则炸出（KV 传输不该走 call）。"""

    def call(self, device_id: str, model_id: str, ctx: str):
        raise AssertionError("KV 传输复用 RemoteChannel，不应触发模型推理 call")


# 反序列化成功时返回的「续算句柄」哨兵（真机实现里是 torch 内部状态，骨架不 import torch）。
_HANDLE = object()


def _run_pipeline(
    *,
    target: KVModelSpec | None = None,
    deserialize_returns=_HANDLE,
    max_tokens: int = 1,
):
    """装配四段 fake 跑一次 migrate_kv，返回 (result, calls, transport, resumer)。"""
    calls = _Calls()
    source = _spec(model_id="model:qwen3-8b:v1")
    target = target or _spec(model_id="model:qwen3-8b-awq:v1")  # 同架构不同 id
    meta = _meta(source=source)
    payload = _payload()
    serializer = _FakeSerializer(calls, meta, payload)
    transport = _FakeTransport(calls)
    deserializer = _FakeDeserializer(calls, deserialize_returns)
    resumer = _FakeResumer(calls, KVResumeOutcome(output_tokens=(7,), ttft_ms=12.5))
    channel = _FakeChannel()

    result = migrate_kv(
        serializer=serializer,
        transport=transport,
        channel=channel,  # type: ignore[arg-type]
        deserializer=deserializer,
        resumer=resumer,
        source_model_id=source.model_id,
        target=target,
        target_device_id="dev-synco",
        cache=object(),
        token_ids=meta.token_ids,
        max_tokens=max_tokens,
    )
    return result, calls.items, transport, resumer


def test_pipeline_happy_path_runs_four_stages_in_order():
    result, calls, transport, resumer = _run_pipeline(max_tokens=7)

    assert result.resumed_from_kv is True
    assert result.baseline == "kv-migration"
    assert result.ttft_ms == 12.5
    assert result.output_tokens == (7,)
    assert result.reason is None

    # 顺序：serialize → transfer → deserialize → resume
    assert [c[0] for c in calls] == ["serialize", "transfer", "deserialize", "resume"]
    # 阶段入参透传
    assert calls[0][1] == "model:qwen3-8b:v1"
    assert calls[1][1] == "dev-synco"
    assert calls[2][1] == "model:qwen3-8b-awq:v1"
    assert resumer.last_max_tokens == 7


def test_pipeline_transfer_reuses_injected_channel_and_payload():
    result, _, transport, _ = _run_pipeline()
    assert result.resumed_from_kv is True
    channel, target_device_id, meta, payload = transport.received  # type: ignore[misc]
    assert target_device_id == "dev-synco"
    assert meta.source.model_id == "model:qwen3-8b:v1"
    assert meta.payload_size_bytes == len(payload.data)
    # 传输段拿到的正是注入的 RemoteChannel，且只搬字节（不篡改 payload）。
    assert isinstance(channel, _FakeChannel)
    assert payload.data == b"kv!!"


def test_pipeline_incompatible_skips_transfer_and_resume():
    # 架构不同（27B→9B 类）：对齐不可行 → 回归「重新 prefill」基线，不搬字节、不续算。
    target = _spec(model_id="model:qwen3.5-9b:v1", num_layers=28, num_heads=28, hidden_dim=3584)
    result, calls, transport, resumer = _run_pipeline(target=target)

    assert result.resumed_from_kv is False
    assert result.baseline == "re-prefill"
    assert result.ttft_ms is None
    assert result.reason is not None and "层数 32≠28" in result.reason
    assert [c[0] for c in calls] == ["serialize"]
    assert transport.received is None
    # 续算未被调用 → 未伪造 KV 续算降 TTFT。
    assert all(c[0] != "resume" for c in calls)


def test_pipeline_deserialize_none_falls_back_to_repfill():
    result, calls, _, resumer = _run_pipeline(deserialize_returns=None)

    assert result.resumed_from_kv is False
    assert result.baseline == "re-prefill"
    assert result.reason == "反序列化注入失败"
    # 传输照常发生（字节已搬），但注入失败 → 不续算。
    assert [c[0] for c in calls] == ["serialize", "transfer", "deserialize"]
    assert all(c[0] != "resume" for c in calls)