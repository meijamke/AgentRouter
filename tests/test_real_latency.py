"""M3-⑤ real_latency.py 单测：本地推理吞吐换算/两阶段测量 + 星闪 RTT 滑窗/测量 + 回填。

覆盖：
- 吞吐换算：``input_tps_from_run`` / ``output_tps_from_run`` / ``prefill_estimate_ms``；
- ``LocalLatencySampler``：fake client factory 注入验两阶段控制流（输入 max_tokens=1、
  输出 max_tokens=K）、吞吐数值正确、非 ok / token 非法抛 ``LatencyMeasurementError``；
- ``aggregate_tps``：中位数/均值、空样本 / tier 不一致抛异常；
- 星闪 RTT：``SlidingRttWindow`` 滑动淘汰 + 均值/中位/最新；``RttMeasurer`` 走 mock 介质
  的组网控制流（发现/认证/建链/ping-pong），未发现对端 / pong 校验失败抛异常；
- 回填：``build_backfill_payload`` / JSON 写读往返 / ``render_config_snippet``；
- 真机测量（真实本地推理 + 真射频）由 ``probe_device_latency.py`` 单独跑，不进 pytest。
"""

from __future__ import annotations

import json

import pytest

from device_env import UnknownDeviceError
from mesh_env import SparkLinkMedium
from real_latency import (
    LatencyDevice,
    LatencyMeasurementError,
    LocalLatencySampler,
    SlidingRttWindow,
    aggregate_tps,
    build_backfill_payload,
    build_rtt_measurer,
    build_rtt_responder,
    input_tps_from_run,
    latency_devices,
    load_backfill_json,
    output_tps_from_run,
    prefill_estimate_ms,
    render_config_snippet,
    summarize_rtt,
    write_backfill_json,
)
from scoring_pipeline import ApiResult


# ---------------------------------------------------------------- 吞吐换算（纯逻辑）

def test_input_tps_from_run_divides_tokens_by_seconds():
    assert input_tps_from_run(500, 1000.0) == pytest.approx(500.0)


def test_input_tps_from_run_returns_zero_on_invalid_inputs():
    assert input_tps_from_run(0, 1000.0) == 0.0
    assert input_tps_from_run(500, 0.0) == 0.0


def test_prefill_estimate_ms_uses_measured_input_tps():
    assert prefill_estimate_ms(50, 500.0) == pytest.approx(100.0)


def test_output_tps_from_run_subtracts_prefill_from_total():
    # decode = 2100 - 100 = 2000ms，output_tps = 200 / 2.0 = 100。
    assert output_tps_from_run(200, 2100.0, 100.0) == pytest.approx(100.0)


def test_output_tps_from_run_returns_zero_when_decode_nonpositive():
    assert output_tps_from_run(200, 100.0, 100.0) == 0.0
    assert output_tps_from_run(0, 1000.0, 0.0) == 0.0


# ---------------------------------------------------------------- 两阶段本地推理采样

_DEVICE = LatencyDevice("weak", "synco", "http://192.168.3.4:8091/v1", "Qwen3.5-0.8B-4bit", "model:qwen2.5-7b:v1")


class _FakeLatencyClient:
    """按构造结果回传；记录调用次数与 model_id。"""

    def __init__(self, result: ApiResult) -> None:
        self._result = result
        self.calls = 0
        self.model_id: str | None = None

    def complete(self, model_id: str, messages) -> ApiResult:
        self.calls += 1
        self.model_id = model_id
        return self._result


def _factory_with(input_result: ApiResult, output_result: ApiResult):
    """返回 (factory, seen)：factory 按 max_tokens 分派输入/输出阶段结果，seen 记录调用参数。"""
    seen: dict[int, str] = {}

    def factory(base_url: str, max_tokens: int) -> _FakeLatencyClient:
        seen[max_tokens] = base_url
        return _FakeLatencyClient(input_result if max_tokens == 1 else output_result)

    return factory, seen


def test_sampler_measures_two_phase_tps_with_fake_client():
    input_result = ApiResult(status="ok", input_tokens=1000, output_tokens=1, latency_ms=2000.0)
    output_result = ApiResult(status="ok", input_tokens=50, output_tokens=200, latency_ms=2100.0)
    factory, seen = _factory_with(input_result, output_result)

    sampler = LocalLatencySampler(factory, rounds=3)
    samples = sampler.sample_tier(_DEVICE)

    assert len(samples) == 3
    assert seen == {1: _DEVICE.base_url, 128: _DEVICE.base_url}
    for sample in samples:
        assert sample.tier == "weak"
        assert sample.profile_id == "model:qwen2.5-7b:v1"
        assert sample.input_tokens == 1000
        assert sample.input_tps == pytest.approx(500.0)  # 1000 / 2.0s
        assert sample.output_tokens == 200
        assert sample.output_tps == pytest.approx(100.0)  # 200 / (2.1 - 0.1)s


def test_sampler_raises_on_failed_input_phase():
    factory, _ = _factory_with(
        ApiResult(status="error", error="endpoint down"),
        ApiResult(status="ok"),
    )
    with pytest.raises(LatencyMeasurementError):
        LocalLatencySampler(factory, rounds=1).sample_tier(_DEVICE)


def test_sampler_raises_on_nonpositive_input_tps():
    factory, _ = _factory_with(
        ApiResult(status="ok", input_tokens=0, output_tokens=1, latency_ms=100.0),
        ApiResult(status="ok"),
    )
    with pytest.raises(LatencyMeasurementError):
        LocalLatencySampler(factory, rounds=1).sample_tier(_DEVICE)


def test_sampler_measure_maps_tier_to_samples():
    factory, _ = _factory_with(
        ApiResult(status="ok", input_tokens=1000, output_tokens=1, latency_ms=2000.0),
        ApiResult(status="ok", input_tokens=50, output_tokens=200, latency_ms=2100.0),
    )
    result = LocalLatencySampler(factory, rounds=2).measure({"weak": _DEVICE})
    assert set(result) == {"weak"}
    assert len(result["weak"]) == 2


# ---------------------------------------------------------------- 汇总（中位数/均值）

def _sample(tier: str, input_tps: float, output_tps: float) -> object:
    from real_latency import InferenceLatencySample

    return InferenceLatencySample(
        tier=tier,
        device_id="synco",
        model_id="m",
        profile_id=f"profile:{tier}",
        input_tokens=100,
        input_tps=input_tps,
        output_tokens=100,
        output_tps=output_tps,
        timestamp=1.0,
    )


def test_aggregate_tps_reports_median_and_mean():
    samples = [
        _sample("weak", 500.0, 90.0),
        _sample("weak", 400.0, 80.0),
        _sample("weak", 600.0, 100.0),
    ]
    summary = aggregate_tps(samples)  # type: ignore[arg-type]
    assert summary.input_tps_median == pytest.approx(500.0)
    assert summary.input_tps_mean == pytest.approx(500.0)
    assert summary.output_tps_median == pytest.approx(90.0)  # 80/90/100 → 中位 90
    assert summary.output_tps_mean == pytest.approx(90.0)
    assert summary.n_samples == 3


def test_aggregate_tps_rejects_inconsistent_tiers():
    samples = [_sample("weak", 1.0, 1.0), _sample("strong", 2.0, 2.0)]
    with pytest.raises(ValueError):
        aggregate_tps(samples)  # type: ignore[arg-type]


def test_aggregate_tps_rejects_empty():
    with pytest.raises(ValueError):
        aggregate_tps([])


# ---------------------------------------------------------------- 星闪 RTT 滑窗

def test_sliding_window_evicts_oldest_and_reports_stats():
    window = SlidingRttWindow(maxlen=3)
    for rtt in (1.0, 2.0, 3.0, 4.0):
        window.add(rtt)
    assert window.count == 3
    assert window.values() == (2.0, 3.0, 4.0)  # 最老的 1.0 被淘汰
    assert window.latest() == 4.0
    assert window.mean() == pytest.approx(3.0)
    assert window.median() == pytest.approx(3.0)


def test_sliding_window_empty_returns_knowable_defaults():
    window = SlidingRttWindow()
    assert window.count == 0
    assert window.latest() is None
    assert window.mean() == 0.0
    assert window.median() == 0.0


def test_summarize_rtt_aggregates_samples():
    from real_latency import RttSample

    samples = [
        RttSample("jiuwen", "synco", 1.0, 1.0),
        RttSample("jiuwen", "synco", 2.0, 2.0),
        RttSample("jiuwen", "synco", 3.0, 3.0),
    ]
    summary = summarize_rtt(samples)
    assert summary.initiator == "jiuwen"
    assert summary.responder == "synco"
    assert summary.n_samples == 3
    assert summary.latest_ms == 3.0
    assert summary.mean_ms == pytest.approx(2.0)
    assert summary.median_ms == pytest.approx(2.0)


# ---------------------------------------------------------------- 星闪 RTT 测量（mock 介质）

def test_rtt_measurer_pings_through_mock_medium():
    medium = SparkLinkMedium()
    build_rtt_responder("synco", medium)
    measurer = build_rtt_measurer("jiuwen", medium)
    measurer.discover()

    # 认证 + 建链 + ping/pong 控制流在 mock 介质上真实走通，RTT 非负（≈0）。
    assert measurer.ping_once("synco") >= 0.0


def test_rtt_measurer_measure_returns_round_samples():
    medium = SparkLinkMedium()
    build_rtt_responder("synco", medium)
    measurer = build_rtt_measurer("jiuwen", medium)
    measurer.discover()

    samples = measurer.measure("synco", rounds=5)
    assert len(samples) == 5
    assert all(s.initiator == "jiuwen" and s.responder == "synco" for s in samples)
    assert all(s.rtt_ms >= 0.0 for s in samples)


def test_rtt_measurer_raises_on_undiscovered_peer():
    medium = SparkLinkMedium()
    measurer = build_rtt_measurer("jiuwen", medium)
    measurer.discover()  # 没有任何邻居广播
    with pytest.raises(UnknownDeviceError):
        measurer.ping_once("ghost")


def test_rtt_measurer_converts_recv_timeout_to_link_lost():
    # 真硬件 pong 丢失/断连时 recv 超时：ping_once 应抛 LinkLostError（交由上层重试），
    # 而不是无限阻塞（m15）。
    from mesh_env import (
        InMemorySparkLinkRadio,
        LinkLostError,
        MeshAuthenticator,
        MeshDeviceRegistry,
    )
    from real_latency import RttMeasurer

    medium = SparkLinkMedium()
    build_rtt_responder("synco", medium)
    base = InMemorySparkLinkRadio("jiuwen", medium)

    class _TimeoutRadio:
        """除 recv 外全部委托给真实 mock 星闪；recv 模拟真硬件超时。"""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def recv(self, link, timeout_ms=None):
            raise TimeoutError("pong lost")

    measurer = RttMeasurer(
        _TimeoutRadio(base), MeshAuthenticator(base), MeshDeviceRegistry(base), "jiuwen"
    )
    measurer.discover()

    with pytest.raises(LinkLostError):
        measurer.ping_once("synco")


def test_decode_pong_rejects_mismatched_nonce():
    from real_latency import _decode_pong, _encode_ping, _encode_pong

    nonce = b"\x01\x02\x03\x04"
    with pytest.raises(ValueError):
        _decode_pong(_encode_pong(b"\x00"), nonce)
    # 合法往返：echo 回来的就是发出去的 nonce。
    _decode_pong(_encode_pong(nonce), nonce)  # 不抛
    # 非 pong 载荷（如浏览器式任意字节）也会校验失败。
    with pytest.raises(ValueError):
        _decode_pong(b"garbage", nonce)
    assert _encode_ping(nonce).startswith(b"agentrouter-rtt-ping:")


# ---------------------------------------------------------------- 回填

def _tps_summary(tier: str, input_tps: float, output_tps: float) -> object:
    from real_latency import TpsSummary

    return TpsSummary(
        tier=tier,
        profile_id=f"profile:{tier}",
        n_samples=5,
        input_tps_median=input_tps,
        input_tps_mean=input_tps,
        output_tps_median=output_tps,
        output_tps_mean=output_tps,
    )


def _rtt_summary() -> object:
    from real_latency import RttSummary

    return RttSummary("jiuwen", "synco", n_samples=20, latest_ms=1.5, mean_ms=1.25, median_ms=1.2)


def test_build_backfill_payload_maps_profile_ids_and_rtt():
    payload = build_backfill_payload(
        {"weak": _tps_summary("weak", 33.4, 15.2), "strong": _tps_summary("strong", 12.1, 6.7)},
        {"jiuwen-synco": _rtt_summary()},
    )
    assert payload["tps"]["profile:weak"] == {
        "input_tps": 33.4,
        "output_tps": 15.2,
        "n_samples": 5.0,
    }
    assert payload["rtt"]["jiuwen-synco"]["sliding_mean_ms"] == 1.25
    assert payload["rtt"]["jiuwen-synco"]["median_ms"] == 1.2


def test_backfill_json_roundtrip(tmp_path):
    payload = build_backfill_payload(
        {"weak": _tps_summary("weak", 33.0, 15.0)},
        {"jiuwen-synco": _rtt_summary()},
    )
    out = write_backfill_json(tmp_path / "latency_backfill.json", payload)
    loaded = load_backfill_json(out)
    assert loaded == json.loads(json.dumps(payload))  # 写读往返一致


def test_backfill_load_missing_file_returns_empty():
    assert load_backfill_json("/nonexistent/no/file.json") == {}


def test_render_config_snippet_lists_profiles_and_rtt():
    payload = build_backfill_payload(
        {"weak": _tps_summary("weak", 33.4, 15.2)},
        {"jiuwen-synco": _rtt_summary()},
    )
    snippet = render_config_snippet(payload)
    assert "profile:weak" in snippet
    assert "input_tps=33.4 output_tps=15.2" in snippet
    assert "jiuwen-synco" in snippet
    assert "sliding_mean=1.25ms" in snippet


# ---------------------------------------------------------------- 测量目标设备表

def test_latency_devices_bind_three_tiers_to_profiles():
    devices = latency_devices()
    assert set(devices) == {"weak", "medium", "strong"}
    assert devices["weak"].profile_id == "model:qwen2.5-7b:v1"
    assert devices["medium"].profile_id == "model:qwen2.5-32b:v1"
    assert devices["strong"].profile_id == "model:deepseek-v4.1-flash:v1"
    # 物理设备两台：jiuwen（strong）+ synco（medium/weak 共置）。
    assert devices["strong"].device_id == "jiuwen"
    assert devices["medium"].device_id == "synco"
    assert devices["weak"].device_id == "synco"


def test_latency_devices_env_override(monkeypatch):
    monkeypatch.setenv("AGENTROUTER_LATENCY_BASE_URL_STRONG", "http://localhost:8081/v1/")
    monkeypatch.setenv("AGENTROUTER_LATENCY_MODEL_WEAK", "qwen3:0.6b")
    devices = latency_devices()
    assert devices["strong"].base_url == "http://localhost:8081/v1"  # rstrip("/")
    assert devices["weak"].model_id == "qwen3:0.6b"


# ---------------------------------------------------------------- 边界（T8）

def test_summarize_rtt_empty_samples_raises():
    # 空 RTT 样本无法汇总 → 明确 ValueError，不静默产出无意义统计。
    with pytest.raises(ValueError):
        summarize_rtt([])


def test_render_config_snippet_tolerates_missing_keys():
    # 回填 payload 缺 key（如手改/旧版文件）时用 nan 占位，不 KeyError。
    payload = {"tps": {"profile:weak": {"output_tps": 15.0}}, "rtt": {"a-b": {"sliding_mean_ms": 1.0}}}
    snippet = render_config_snippet(payload)
    assert "profile:weak" in snippet
    assert "input_tps=nan" in snippet
    assert "output_tps=15.0" in snippet
    assert "median=nanms" in snippet  # rtt 缺 median 用 nan 占位