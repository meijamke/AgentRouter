"""⑥b KV 迁移测量探针业务逻辑的单测。

验证（全部注入 fake，不碰网络/真实模型）：

1. 三档 KV 架构声明互不兼容——跨模型（27B→9B、0.8B→9B）:func:`check_alignment` 判不兼容，
   诚实红线：不伪造 KV 迁移降 TTFT；
2. 两份对照场景正确：跨设备（strong@jiuwen → medium@synco）+ 同设备（weak/medium 共置 synco）；
3. :class:`KVProbeRunner` 复用四段骨架：对齐不兼容 → ``kv_ttft_ms=None`` + ``baseline=re-prefill``，
   传输/反序列化/续算三段不被触发（触发即抛 NotImplementedError，不伪造续算）；
4. 「重新 prefill」TTFT 用目标设备 ``max_tokens=1`` 实测、取多轮中位数；测量失败如实报 None；
5. 声明序列化段只产架构元数据 + 空 payload（真实 KV dump 由 operator 真机接入）；
6. 对比表渲染含场景 / 「不可行」 / 基线。
"""

from __future__ import annotations

import pytest

from interfaces.kv_migration import check_alignment
from kv_migration_probe import (
    DEFAULT_SCENARIOS,
    KV_MODEL_SPECS,
    KVProbeRunner,
    KVProbeScenario,
    _DeclaredSerializer,
    _ProbeOnlyStage,
    render_kv_table,
)
from real_latency import LatencyDevice, latency_devices
from scoring_pipeline import ApiResult


# ---------------------------------------------------------------- 样本数据

def _device(tier: str, device_id: str) -> LatencyDevice:
    return LatencyDevice(
        tier=tier,
        device_id=device_id,
        base_url=f"http://{device_id}/v1",
        model_id=KV_MODEL_SPECS[tier].model_id,
        profile_id=f"model:{tier}:v1",
    )


DEVICES = {
    "strong": _device("strong", "jiuwen"),
    "medium": _device("medium", "synco"),
    "weak": _device("weak", "synco"),
}


class _FakeClient:
    def __init__(self, results: list[ApiResult]) -> None:
        self._results = list(results)
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, model_id: str, messages: list[dict]) -> ApiResult:
        self.calls.append((model_id, messages))
        if not self._results:
            return ApiResult(status="ok", latency_ms=10.0, input_tokens=100, output_tokens=1)
        return self._results.pop(0)


def _ok(latency_ms: float, input_tokens: int = 100) -> ApiResult:
    return ApiResult(status="ok", latency_ms=latency_ms, input_tokens=input_tokens, output_tokens=1)


def _factory(latencies: list[float]) -> tuple[object, dict]:
    """返回 (client_factory, seen)，seen 记录 factory 收到的 (base_url, max_tokens)。"""
    seen: dict = {"calls": []}

    def make(base_url: str, max_tokens: int) -> _FakeClient:
        seen["calls"].append((base_url, max_tokens))
        return _FakeClient([_ok(lat) for lat in latencies])

    return make, seen


# ---------------------------------------------------------------- 架构声明（诚实红线）

def test_three_tier_specs_are_cross_model_incompatible():
    # 跨设备 strong(27B) → medium(9B) 与同设备 weak(0.8B) → medium(9B) 架构均不兼容。
    for source_tier in ("strong", "weak"):
        alignment = check_alignment(KV_MODEL_SPECS[source_tier], KV_MODEL_SPECS["medium"])
        assert alignment.compatible is False
        assert "层数" in (alignment.reason or "")


def test_model_specs_declare_distinct_architectures():
    # 三档层数/头数/隐维互异（参数量差 3×~33×，架构不可能字节对齐）。
    layers = {t: KV_MODEL_SPECS[t].num_layers for t in ("weak", "medium", "strong")}
    assert len(set(layers.values())) == 3


# ---------------------------------------------------------------- 场景定义

def test_default_scenarios_two_cross_and_same_device():
    assert len(DEFAULT_SCENARIOS) == 2
    assert DEFAULT_SCENARIOS[0].cross_device is True
    assert DEFAULT_SCENARIOS[0].source_tier == "strong"
    assert DEFAULT_SCENARIOS[0].target_tier == "medium"
    assert DEFAULT_SCENARIOS[1].cross_device is False
    assert DEFAULT_SCENARIOS[1].source_tier == "weak"
    assert DEFAULT_SCENARIOS[1].target_tier == "medium"


def test_scenarios_map_to_physical_devices_jiuwen_synco():
    # 默认端点表里 strong@jiuwen、medium/weak 共置 synco（跨设备 vs 同设备的物理语义）。
    devices = latency_devices()
    assert devices["strong"].device_id != devices["medium"].device_id
    assert devices["weak"].device_id == devices["medium"].device_id


# ---------------------------------------------------------------- runner 控制流

def test_runner_incompatible_falls_back_to_reprefill_and_measures_ttft():
    make, seen = _factory([12.0])
    runner = KVProbeRunner(client_factory=make, devices=DEVICES, rounds=1)
    row = runner.run_scenario(DEFAULT_SCENARIOS[0])

    # 骨架判定：对齐不兼容 → KV 迁移不可行，如实标 re-prefill 基线。
    assert row.kv_ttft_ms is None
    assert row.baseline == "re-prefill"
    assert "层数" in row.kv_note
    # 跨设备语义 + 端点/模型名解析。
    assert row.cross_device is True
    assert row.source_device == "jiuwen"
    assert row.target_device == "synco"
    assert row.source_model == "Qwen3.8-27B-4bit"
    assert row.target_model == "Qwen3.5-9B-4bit"
    # re-prefill TTFT 实测（max_tokens=1 单 token 生成，延迟由 prefill 主导）。
    assert row.re_prefill_ttft_ms == 12.0
    assert "max_tokens=1" in row.re_prefill_note  # note 如实写明单 token 生成口径
    # client_factory 用目标设备端点 + max_tokens=1。
    assert seen["calls"] == [("http://synco/v1", 1)]


def test_runner_same_device_weak_to_medium():
    make, _ = _factory([8.0])
    runner = KVProbeRunner(client_factory=make, devices=DEVICES, rounds=1)
    row = runner.run_scenario(DEFAULT_SCENARIOS[1])

    assert row.cross_device is False
    assert row.source_device == "synco"
    assert row.target_device == "synco"
    assert row.source_model == "Qwen3.5-0.8B-4bit"
    assert row.kv_ttft_ms is None
    assert row.baseline == "re-prefill"


def test_runner_re_prefill_takes_median_across_rounds():
    make, _ = _factory([30.0, 10.0, 20.0])
    runner = KVProbeRunner(client_factory=make, devices=DEVICES, rounds=3)
    row = runner.run_scenario(DEFAULT_SCENARIOS[0])
    assert row.re_prefill_ttft_ms == 20.0


def test_runner_measurement_failure_reported_honestly():
    def failing_factory(base_url: str, max_tokens: int) -> _FakeClient:
        return _FakeClient([ApiResult(status="error", latency_ms=0.0, error="端点不可达")])

    runner = KVProbeRunner(client_factory=failing_factory, devices=DEVICES, rounds=1)
    row = runner.run_scenario(DEFAULT_SCENARIOS[0])

    assert row.re_prefill_ttft_ms is None
    assert "失败" in row.re_prefill_note
    assert row.baseline == "re-prefill"  # 测量失败也不伪造 KV 迁移


def test_probe_only_stages_never_fake_resume():
    # 传输/反序列化/续算三段在 probe 内是占位：触发即抛 NotImplementedError，绝不伪造续算 TTFT。
    stage = _ProbeOnlyStage()
    with pytest.raises(NotImplementedError):
        stage.transfer()
    with pytest.raises(NotImplementedError):
        stage.deserialize()
    with pytest.raises(NotImplementedError):
        stage.resume()


# ---------------------------------------------------------------- 声明序列化段

def test_declared_serializer_emits_metadata_and_empty_payload():
    spec = KV_MODEL_SPECS["strong"]
    serializer = _DeclaredSerializer(spec, token_ids=())
    meta, payload = serializer.serialize(spec.model_id, cache=object(), token_ids=())

    assert meta.source is spec
    assert meta.payload_size_bytes == 0
    assert payload.data == b""  # 真实 KV dump 由 operator 真机接入，probe 不伪造 payload
    assert meta.payload_format == "declared"


# ---------------------------------------------------------------- 对比表渲染

def test_render_table_contains_scenario_fallback_and_baseline():
    make, _ = _factory([15.0])
    runner = KVProbeRunner(client_factory=make, devices=DEVICES, rounds=1)
    rows = runner.run(DEFAULT_SCENARIOS)

    table = render_kv_table(rows)
    assert "跨设备" in table
    assert "同设备" in table
    assert "不可行" in table  # KV 迁移列如实标不可行
    assert "层数" in table  # 不可行原因（对齐不兼容的架构 mismatch）随表如实展示
    assert "re-prefill" in table
    assert "15.0ms" in table
