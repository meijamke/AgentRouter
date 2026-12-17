"""M3-④ real_telemetry.py 单测：真实采集（psutil 真读 + fake 映射）+ 折扣/阈值校准。

覆盖：
- ``SystemTelemetrySource``：真实读 psutil（内存/负载/网卡真实值）＋ 注入 fake psutil 验
  电量/温度/网卡/signal 的映射与「读不到 → None」诚实降级；
- ``SimulatedDeviceTelemetrySource``：轻量模拟设备状态机真实演化（电量缓降、值有界）；
- ``TelemetryCollector``：心跳刷新缓存 + 实时查 + 未心跳 KeyError；
- ``LiveDeviceRegistry``：采集值进 ``query()``（替换 M1 静态表数值）、``discover()`` 先心跳；
- ``DiscountEMA``：初始加载测 d0、运行时刻 EMA、热降频时 d 跟随下降、DiscountFn 兼容；
- ``ThresholdCalibrator``：分位点校准 + 安全夹取 + 样本不足返回 None；
- 端到端：模拟设备 → 采集 → ``LiveDeviceRegistry`` → 校准阈值 + 折扣 EMA → ``InstanceSelector``。

真实本机采集冒烟由 ``probe_real_telemetry.py`` 单独跑，不进 pytest。
"""

from __future__ import annotations

import pytest

from agent import InstanceSelector
from interfaces import DeviceState
from real_env import EDGE_DEVICE_PROFILES
import real_telemetry
from real_telemetry import (
    DEFAULT_BATTERY_WHEN_UNKNOWN_PCT,
    DEFAULT_SIGNAL_WHEN_UNKNOWN,
    DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C,
    MAX_DISCOUNT_RATIO,
    DiscountEMA,
    LiveDeviceRegistry,
    SimulatedDeviceTelemetrySource,
    SystemTelemetrySource,
    TelemetryCollector,
    TelemetrySample,
    ThresholdCalibrator,
    output_tps_from_run,
    to_device_state,
)


# ---------------------------------------------------------------- 测试替身


class _FakeSensorsBattery:
    def __init__(self, percent: float, power_plugged: bool) -> None:
        self.percent = percent
        self.power_plugged = power_plugged


class _FakeNIC:
    def __init__(self, isup: bool, speed: float) -> None:
        self.isup = isup
        self.speed = speed


class _FakePsutil:
    """确定性 psutil 替身：验 SystemTelemetrySource 的映射逻辑（不真读本机）。"""

    def __init__(
        self,
        *,
        available_bytes: int = 8 * 2**30,
        battery=_FakeSensorsBattery(80.0, False),
        temperatures=True,
        temp_value=45.0,
        net_ifs=None,
    ) -> None:
        self._available = available_bytes
        self._battery = battery
        self._temperatures = temperatures
        self._temp_value = temp_value
        self._net_ifs = net_ifs or {
            "Loopback Pseudo-Interface 1": _FakeNIC(True, 0),
            "WLAN": _FakeNIC(True, 650),
        }
        self._cpu_calls = 0

    def virtual_memory(self):
        class _VM:
            available = self._available

        return _VM()

    def sensors_battery(self):
        return self._battery

    def sensors_temperatures(self):
        if self._temperatures is False:
            raise AttributeError("no attribute")
        if self._temperatures is None:
            return {}
        class _T:
            current = self._temp_value

        return {"coretemp": [_T()]}

    def net_if_stats(self):
        return self._net_ifs

    def cpu_percent(self, interval=None):
        self._cpu_calls += 1
        return 0.0 if self._cpu_calls == 1 else 30.0


class _FixedSource:
    """回传固定快照的采集源，记录 sample 调用次数。"""

    def __init__(self, sample: TelemetrySample) -> None:
        self._sample = sample
        self.calls = 0

    def sample(self) -> TelemetrySample:
        self.calls += 1
        return self._sample


def _sample(device_id: str, **overrides) -> TelemetrySample:
    base = dict(
        device_id=device_id,
        timestamp=1.0,
        memory_available_gb=6.0,
        battery_pct=80.0,
        power_plugged=False,
        temperature_c=42.0,
        network_type="sparklink",
        bandwidth_mbps=20.0,
        signal_strength=0.9,
        load=0.4,
    )
    base.update(overrides)
    return TelemetrySample(**base)


# ---------------------------------------------------------------- 真实本机采集


def test_system_telemetry_source_reads_real_psutil_metrics():
    src = SystemTelemetrySource("host")
    sample = src.sample()
    assert sample.device_id == "host"
    assert sample.memory_available_gb > 0  # 真实读 virtual_memory().available
    assert 0.0 <= sample.load <= 1.0
    assert sample.network_type in {"WiFi", "ethernet"}
    assert sample.bandwidth_mbps >= 0
    # 温度传感器 / 电量 / 信号：平台可能拿不到，但必须是合法值或诚实 None。
    assert sample.temperature_c is None or sample.temperature_c > 0
    assert sample.battery_pct is None or 0.0 <= sample.battery_pct <= 100.0
    assert sample.signal_strength is None or 0.0 <= sample.signal_strength <= 1.0


# ---------------------------------------------------------------- 采集映射（fake psutil）


def test_system_source_desktop_no_battery_reports_none_and_plugged():
    ps = _FakePsutil(battery=_FakeSensorsBattery(0, True))
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    sample = src.sample()
    assert sample.battery_pct is None  # 台式机无真实电池 → 诚实 None
    assert sample.power_plugged is True


def test_system_source_missing_battery_interface_reports_none_and_plugged():
    ps = _FakePsutil(battery=None)
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    sample = src.sample()
    assert sample.battery_pct is None
    assert sample.power_plugged is True


def test_system_source_reports_real_battery_percent():
    ps = _FakePsutil(battery=_FakeSensorsBattery(73.0, False))
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    assert src.sample().battery_pct == 73.0


def test_system_source_temperature_sensor_absent_reports_none():
    ps = _FakePsutil(temperatures=False)  # Windows：无 sensors_temperatures 属性
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    assert src.sample().temperature_c is None


def test_system_source_temperature_sensor_empty_reports_none():
    ps = _FakePsutil(temperatures=None)  # Linux：属性在但返回空
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    assert src.sample().temperature_c is None


def test_system_source_reads_temperature_max_across_sensors():
    ps = _FakePsutil(temperatures=True, temp_value=67.0)
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    assert src.sample().temperature_c == 67.0


def test_system_source_picks_active_wireless_nic():
    ps = _FakePsutil(net_ifs={"WLAN": _FakeNIC(True, 650), "Loopback": _FakeNIC(True, 0)})
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: None)
    sample = src.sample()
    assert sample.network_type == "WiFi"
    assert sample.bandwidth_mbps == 650


def test_system_source_uses_injected_signal_reader():
    ps = _FakePsutil()
    src = SystemTelemetrySource("host", psutil_module=ps, read_signal=lambda: 0.9)
    assert src.sample().signal_strength == 0.9


# ---------------------------------------------------------------- 原始 → DeviceState 诚实默认


def test_to_device_state_backfills_unknown_metrics_with_documented_defaults():
    sample = _sample(
        "device-weak", battery_pct=None, temperature_c=None, signal_strength=None
    )
    state = to_device_state(sample, deployed_models=("model:qwen2.5-7b:v1",))
    assert state.online is True
    assert state.battery_pct == DEFAULT_BATTERY_WHEN_UNKNOWN_PCT
    assert state.temperature_c == DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C
    assert state.network.signal_strength == DEFAULT_SIGNAL_WHEN_UNKNOWN
    assert state.deployed_models == ("model:qwen2.5-7b:v1",)
    assert state.model_busy == {"model:qwen2.5-7b:v1": False}


def test_to_device_state_preserves_real_values_when_present():
    sample = _sample("device-medium", battery_pct=55.0, temperature_c=71.0, signal_strength=0.6)
    state = to_device_state(sample, deployed_models=("model:qwen2.5-32b:v1",))
    assert state.battery_pct == 55.0
    assert state.temperature_c == 71.0
    assert state.network.signal_strength == 0.6
    assert state.memory_available_gb == 6.0
    assert state.load == 0.4


# ---------------------------------------------------------------- 轻量模拟设备


def test_simulated_device_battery_drains_monotonically_with_bounds():
    src = SimulatedDeviceTelemetrySource("device-sim", seed=7)
    previous = 100.0
    for _ in range(50):
        sample = src.sample()
        assert 5.0 <= sample.battery_pct < previous  # 电量真实缓降
        assert 0.0 <= sample.load <= 1.0
        assert 30.0 <= sample.temperature_c <= 100.0
        assert sample.signal_strength is not None
        previous = sample.battery_pct


def test_simulated_device_deterministic_with_same_seed():
    a = SimulatedDeviceTelemetrySource("d", seed=3)
    b = SimulatedDeviceTelemetrySource("d", seed=3)
    a.sample()
    b.sample()
    sa, sb = a.sample(), b.sample()
    assert sa == sb


# ---------------------------------------------------------------- 心跳 + 实时查


def test_collector_heartbeat_refreshes_cache_and_latest_reads_it():
    weak = _FixedSource(_sample("device-weak"))
    strong = _FixedSource(_sample("device-strong", memory_available_gb=12.0))
    collector = TelemetryCollector({"device-weak": weak, "device-strong": strong})

    collector.heartbeat()
    assert collector.latest("device-weak").memory_available_gb == 6.0
    assert collector.latest("device-strong").memory_available_gb == 12.0
    assert weak.calls == 1 and strong.calls == 1

    collector.heartbeat()  # 再次心跳 → 重新采集
    assert weak.calls == 2


def test_collector_latest_before_heartbeat_raises():
    collector = TelemetryCollector({"device-weak": _FixedSource(_sample("device-weak"))})
    with pytest.raises(KeyError):
        collector.latest("device-weak")


def test_collector_snapshots_returns_copy():
    weak = _FixedSource(_sample("device-weak"))
    collector = TelemetryCollector({"device-weak": weak})
    collector.heartbeat()
    snapshots = collector.snapshots()
    snapshots.pop("device-weak")
    assert "device-weak" in collector.snapshots()  # 内部缓存未被外部改动影响


# ---------------------------------------------------------------- LiveDeviceRegistry


def test_live_registry_query_builds_device_states_from_collected_values():
    weak = _FixedSource(_sample("device-weak", memory_available_gb=3.5, battery_pct=41.0))
    strong = _FixedSource(_sample("device-strong", memory_available_gb=15.0))
    collector = TelemetryCollector({"device-weak": weak, "device-strong": strong})
    registry = LiveDeviceRegistry(collector, EDGE_DEVICE_PROFILES)
    registry.discover()  # 心跳 + 查

    states = registry.query()
    by_id = {s.device_id: s for s in states}
    assert set(by_id) == {"device-weak", "device-strong"}
    # 采集值真实进入 query()（替换 M1 静态表数值）。
    assert by_id["device-weak"].memory_available_gb == 3.5
    assert by_id["device-weak"].battery_pct == 41.0
    assert by_id["device-weak"].deployed_models == (EDGE_DEVICE_PROFILES["device-weak"],)
    assert by_id["device-strong"].memory_available_gb == 15.0


def test_live_registry_discover_triggers_fresh_heartbeat():
    weak = _FixedSource(_sample("device-weak"))
    registry = LiveDeviceRegistry(
        TelemetryCollector({"device-weak": weak}), EDGE_DEVICE_PROFILES
    )
    registry.discover()
    registry.discover()
    assert weak.calls == 2  # discover 每次都真实重采


def test_live_registry_skips_devices_without_profile_reconcile():
    ghost = _FixedSource(_sample("device-ghost"))
    registry = LiveDeviceRegistry(
        TelemetryCollector({"device-ghost": ghost}), EDGE_DEVICE_PROFILES
    )
    assert registry.discover() == []


def test_live_registry_skips_unheartbeat_devices():
    # 已 reconcile（有 profile）但尚未心跳的设备：query() 跳过而非 latest() KeyError（m16）。
    src = _FixedSource(_sample("device-weak"))
    registry = LiveDeviceRegistry(
        TelemetryCollector({"device-weak": src}), {"device-weak": "model:x"}
    )
    assert registry.query() == []  # 未心跳 → 无快照 → 跳过
    registry.discover()  # 先心跳
    states = registry.query()
    assert len(states) == 1 and states[0].device_id == "device-weak"


# ---------------------------------------------------------------- 折扣 EMA 校准


def test_discount_ema_initial_load_sets_ratio():
    ema = DiscountEMA(standard_tps=lambda _: 100.0)
    d0 = ema.set_initial("device-weak", "model:x", measured_output_tps=80.0)
    assert d0 == pytest.approx(0.8)
    assert ema.discount("device-weak", "model:x") == pytest.approx(0.8)


def test_discount_ema_observe_moves_toward_measured():
    ema = DiscountEMA(alpha=0.3, standard_tps=lambda _: 100.0)
    ema.set_initial("d", "m", 100.0)  # d=1.0
    updated = ema.observe("d", "m", 50.0)  # 降频 → 0.3*0.5 + 0.7*1.0 = 0.85
    assert updated == pytest.approx(0.85)


def test_discount_ema_unknown_key_returns_default():
    ema = DiscountEMA(standard_tps=lambda _: 100.0, default_discount=1.0)
    assert ema.discount("unknown", "unknown") == 1.0


def test_discount_ema_is_callable_as_discount_fn():
    ema = DiscountEMA(standard_tps=lambda _: 100.0)
    ema.set_initial("d", "m", 60.0)
    assert ema("d", "m") == pytest.approx(0.6)  # DiscountFn 签名 (device_id, model_id)


def test_discount_ema_tracks_thermal_throttling_decay():
    # §4「设备状态不学」验证：热降频时 d 必须跟上实测速度下降。
    ema = DiscountEMA(alpha=0.5, standard_tps=lambda _: 100.0)
    ema.set_initial("d", "m", 100.0)
    values = [100.0, 90.0, 70.0, 50.0, 40.0]
    discounts = [ema.observe("d", "m", v) for v in values[1:]]
    assert discounts == sorted(discounts, reverse=True)  # 单调不增
    assert discounts[-1] < 0.6  # 明显低于初始 d=1.0，跟上降频


def test_discount_ema_clamps_ratio_and_rejects_nonpositive():
    # 实测速度无界 → 夹到 [0, MAX_DISCOUNT_RATIO]；负/0/NaN → 折扣 0（m17）。
    ema = DiscountEMA(standard_tps=lambda _: 100.0)
    assert ema.set_initial("d1", "m", 10000.0) == MAX_DISCOUNT_RATIO  # 顶爆 → 夹上限
    assert ema.set_initial("d2", "m", -5.0) == 0.0  # 负 → 0，不返负 ratio
    assert ema.observe("d3", "m", 0.0) == 0.0
    assert ema.observe("d4", "m", float("nan")) == 0.0


def test_output_tps_from_run():
    assert output_tps_from_run(100, 1000.0) == pytest.approx(100.0)
    assert output_tps_from_run(50, 0.0) == 0.0  # 延迟非法 → 0，不除零


# ---------------------------------------------------------------- 阈值校准


def _state(device_id: str, **overrides) -> DeviceState:
    sample = _sample(device_id, **overrides)
    return to_device_state(sample, deployed_models=("model:x",))


def test_threshold_calibrator_returns_none_with_insufficient_samples():
    cal = ThresholdCalibrator(min_samples=5)
    for _ in range(4):
        cal.observe(_state("d"))
    assert cal.calibrate() is None


def test_threshold_calibrator_derives_percentiles_from_observed_data():
    cal = ThresholdCalibrator(min_samples=10)
    # 内存全 2.0、电量全 15、温度全 70、负载全 0.8 → 阈值直取观测值（在安全区间内）。
    for _ in range(10):
        cal.observe(
            _state("d", memory_available_gb=2.0, battery_pct=15.0, temperature_c=70.0, load=0.8)
        )
    t = cal.calibrate()
    assert t is not None
    assert t.min_memory_gb == pytest.approx(2.0)
    assert t.min_battery_pct == pytest.approx(15.0)
    assert t.max_temperature_c == pytest.approx(70.0)
    assert t.max_load == pytest.approx(0.8)


def test_threshold_calibrator_clamps_to_safety_bounds():
    cal = ThresholdCalibrator(min_samples=10)
    # 温度 50（低于安全下限）→ 夹到 60；温度 100（高于上限）→ 夹到 95。
    for _ in range(10):
        cal.observe(_state("d", temperature_c=50.0))
    assert cal.calibrate().max_temperature_c == pytest.approx(60.0)

    cal2 = ThresholdCalibrator(min_samples=10)
    for _ in range(10):
        cal2.observe(_state("d", temperature_c=100.0))
    assert cal2.calibrate().max_temperature_c == pytest.approx(95.0)


def test_threshold_calibrator_per_device():
    cal = ThresholdCalibrator(min_samples=5)
    for _ in range(5):
        cal.observe(_state("device-a", memory_available_gb=2.0))
        cal.observe(_state("device-b", memory_available_gb=7.0))
    ta = cal.calibrate("device-a")
    tb = cal.calibrate("device-b")
    assert ta.min_memory_gb == pytest.approx(2.0)
    assert tb.min_memory_gb == pytest.approx(7.0)


# ---------------------------------------------------------------- 端到端：采集 → 校准 → 实例选择


def test_end_to_end_live_registry_feeds_calibrated_selector():
    # 固定但「真实采集」的源（每设备一次真实读数）：心跳多轮喂校准器 → LiveDeviceRegistry
    # → 校准阈值 + 折扣 EMA → InstanceSelector（替换 M1 静态表 + 经验阈值）。
    samples = {
        "device-weak": _sample(
            "device-weak", memory_available_gb=6.0, battery_pct=80.0, temperature_c=42.0, load=0.4
        ),
        "device-medium": _sample(
            "device-medium", memory_available_gb=10.0, battery_pct=70.0, temperature_c=45.0, load=0.5
        ),
        "device-strong": _sample(
            "device-strong", memory_available_gb=16.0, battery_pct=90.0, temperature_c=48.0, load=0.4
        ),
    }
    collector = TelemetryCollector({k: _FixedSource(v) for k, v in samples.items()})
    registry = LiveDeviceRegistry(collector, EDGE_DEVICE_PROFILES)

    calibrator = ThresholdCalibrator()
    for _ in range(6):
        for state in registry.discover():
            calibrator.observe(state)
    thresholds = calibrator.calibrate()
    assert thresholds is not None  # 真实采集够样本后校准成功

    # 折扣 EMA：初始加载测各设备速度（标准 100 tps）。
    ema = DiscountEMA(standard_tps=lambda _: 100.0)
    for device_id, profile_id in EDGE_DEVICE_PROFILES.items():
        ema.set_initial(device_id, profile_id, 100.0)

    selector = InstanceSelector(
        registry,
        discount=ema,
        min_memory_gb=thresholds.min_memory_gb,
        min_battery_pct=thresholds.min_battery_pct,
        max_temperature_c=thresholds.max_temperature_c,
        max_load=thresholds.max_load,
    )
    registry.discover()
    # 各设备 1:1 服务一个画像 → 选弱画像只命中 device-weak（校准阈值不误杀健康设备）。
    selection = selector.select([EDGE_DEVICE_PROFILES["device-weak"]], "ctx")
    assert selection.device_id == "device-weak"
    assert selection.model_id == EDGE_DEVICE_PROFILES["device-weak"]


def test_calibrated_thresholds_filter_an_unavailable_device():
    # 校准器只见过健康运行（load 0.4）→ max_load 校准为 0.5（安全下限）。
    calibrator = ThresholdCalibrator(min_samples=6)
    for _ in range(6):
        calibrator.observe(_state("healthy", load=0.4))
    thresholds = calibrator.calibrate()
    assert thresholds is not None
    assert thresholds.max_load == pytest.approx(0.5)

    # 一台 load 0.6（超校准阈值）的设备 → 被可用性过滤排除 → 上云。
    healthy = _FixedSource(_sample("device-weak", load=0.4, memory_available_gb=8.0))
    overloaded = _FixedSource(_sample("device-strong", load=0.6, memory_available_gb=16.0))
    collector = TelemetryCollector({"device-weak": healthy, "device-strong": overloaded})
    registry = LiveDeviceRegistry(collector, EDGE_DEVICE_PROFILES)
    selector = InstanceSelector(
        registry,
        min_memory_gb=thresholds.min_memory_gb,
        min_battery_pct=thresholds.min_battery_pct,
        max_temperature_c=thresholds.max_temperature_c,
        max_load=thresholds.max_load,
    )
    registry.discover()
    selection = selector.select([EDGE_DEVICE_PROFILES["device-strong"]], "ctx")
    assert selection.is_cloud is True  # 唯一候选（device-strong）超负载 → 上云


# ---------------------------------------------------------------- 边界（T7）

def test_read_wlan_signal_parses_netsh_output(monkeypatch):
    class _Proc:
        returncode = 0
        stdout = "    Signal             : 90%\n    Receive rate (Mbps) : 120\n"

    monkeypatch.setattr(real_telemetry.subprocess, "run", lambda *a, **k: _Proc())
    assert real_telemetry._read_wlan_signal() == 0.9


def test_read_wlan_signal_no_signal_line_returns_none(monkeypatch):
    class _Proc:
        returncode = 0
        stdout = "    Name               : WLAN\n"

    monkeypatch.setattr(real_telemetry.subprocess, "run", lambda *a, **k: _Proc())
    assert real_telemetry._read_wlan_signal() is None


def test_read_wlan_signal_nonzero_returncode_returns_none(monkeypatch):
    class _Proc:
        returncode = 1
        stdout = ""

    monkeypatch.setattr(real_telemetry.subprocess, "run", lambda *a, **k: _Proc())
    assert real_telemetry._read_wlan_signal() is None


def test_percentile_single_value():
    # nearest-rank 百分位 n=1：任何 q 都落在唯一元素上。
    assert real_telemetry._percentile([5.0], 0.1) == 5.0
    assert real_telemetry._percentile([5.0], 0.5) == 5.0
    assert real_telemetry._percentile([5.0], 0.99) == 5.0


def test_discount_ema_measured_zero_returns_zero_ratio():
    # 实测输出速度 0 → ratio 0（不崩、不为负）。
    ema = DiscountEMA(standard_tps=lambda m: 10.0)
    assert ema.set_initial("d", "m", 0.0) == 0.0


def test_discount_ema_standard_nonpositive_returns_default():
    # 画像标准速度 ≤ 0 → 回退默认折扣 1.0，避免除零/负比。
    ema = DiscountEMA(standard_tps=lambda m: 0.0)
    assert ema.set_initial("d", "m", 100.0) == 1.0


def test_live_registry_query_before_heartbeat_skips():
    # query() 未 heartbeat → 无快照设备被跳过（m16），返回空而非 KeyError 击穿。
    collector = TelemetryCollector({"device-weak": _FixedSource(_sample("device-weak"))})
    registry = LiveDeviceRegistry(collector, EDGE_DEVICE_PROFILES)
    assert registry.query() == []
