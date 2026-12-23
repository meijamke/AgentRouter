"""M3-④ 真实设备状态采集 + 校准（docs/M3-详细设计.md §2④、§5④）。

M1 的设备状态是 ``device_env.StaticDeviceRegistry`` 里的静态 mock 表（内存/电量/温度/
网络/负载填死值）；M3 换成**真实采集**——心跳 + 实时查，采集值进 ``DeviceRegistry.query()``
替换静态表，并用真实数据校准「设备折扣 d」与「可用性阈值」（M1 的经验值 → 真实值）。

本模块分层（只换实现，不改 agent.py 纯逻辑）：

- :class:`TelemetrySample`：一次真实采集的原始快照（不可用指标为 ``None``，不造假）。
- :class:`TelemetrySource`（Protocol）：采集源，``sample()`` 返回一次真实读数。
  - :class:`SystemTelemetrySource`：真实读本机（psutil 内存/电量/负载/网卡 + ``netsh``
    WLAN 信号；温度传感器 Windows 无、诚实回 ``None``）。
  - :class:`SimulatedDeviceTelemetrySource`：轻量**模拟设备**——内部状态机真实演化
    （电量缓降/负载游走/温度随负载起伏/内存波动/信号抖动），非静态 mock。工单约束允许
    「轻量模拟设备数值」驱动校准逻辑真实跑。
- :class:`TelemetryCollector`：心跳（周期 ``sample()`` 各源刷新缓存）+ 实时查（``latest()``）。
- :class:`LiveDeviceRegistry`：``DeviceRegistry`` 真机实现——``query()`` 把采集值组装成
  :class:`~interfaces.DeviceState`，``discover()`` 先心跳再查。可直接替换 M1 的
  ``StaticDeviceRegistry`` 接进 ``agent.InstanceSelector``。
- :class:`DiscountEMA`：设备折扣 d = 本端实测输出速度 ÷ 该画像标准输出速度（初始加载测
  d0、运行时刻 ``observe()`` EMA 记录）；实现 :class:`agent.DiscountFn` 签名，热降频时
  d 随实测速度下降而下降（§4「设备状态不学」验证的核心）。
- :class:`ThresholdCalibrator` / :class:`Thresholds`：用真实采集的运行包络（分位点）
  校准可用性阈值，输出直接喂 :class:`agent.InstanceSelector` 的阈值参数。

红线（诚实报告）：采集**真实读**本机 / 模拟设备的真实状态，不把静态 mock 冒充真采集；
拿不到的真实指标（如 Windows 无温度传感器）在 ``TelemetrySample`` 里诚实标 ``None``，
只在映射到 :class:`DeviceState`（路由侧要求 float）时按文档化的语义回填保守默认值，
原始快照保留 ``None`` 透明可查。真实采集冒烟见 ``probe_real_telemetry.py``（不进 pytest）。
"""

from __future__ import annotations

import math
import random
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import psutil

from interfaces import DeviceState, NetworkInfo

# ---------------------------------------------------------------- 原始采集快照


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    """一次真实采集的原始快照。

    拿不到的指标为 ``None``（不是填个假值）：例如台式机无电池 → ``battery_pct=None``、
    Windows 无温度传感器 → ``temperature_c=None``、有线网卡无信号 → ``signal_strength=None``。
    """

    device_id: str
    timestamp: float  # 采集时刻（monotonic 秒）
    memory_available_gb: float  # 可用内存（GB）
    battery_pct: float | None  # 电量（0–100）；None=无电池/AC 供电
    power_plugged: bool  # 是否接外接电源
    temperature_c: float | None  # 温度（℃）；None=无温度传感器
    network_type: str  # WiFi / ethernet / sparklink / 5G / …
    bandwidth_mbps: float  # 带宽（Mbps）
    signal_strength: float | None  # 信号强度 0.0–1.0；None=有线链路/读不到
    load: float  # CPU/GPU 负载，归一化 0.0–1.0


class TelemetrySource(Protocol):
    """采集源契约：``sample()`` 返回一次真实读数。"""

    def sample(self) -> TelemetrySample:
        """真实读一次本机/模拟设备状态。"""
        ...


# ---------------------------------------------------------------- 原始 → DeviceState 的诚实默认值

# 映射到 DeviceState（路由侧要求 float）时，拿不到的指标按如下语义回填保守默认：
# - 无电池/AC 供电 → 电池轴不构成约束，视为满电；
# - 无温度传感器 → 假设处于正常温度，热降频由折扣 EMA 兜底（§4）；
# - 有线链路/读不到信号 → 链路 up 即视为满信号。
DEFAULT_BATTERY_WHEN_UNKNOWN_PCT = 100.0
# 无温度传感器时按「正常温度」回填 40℃。该值**刻意低于** ThresholdCalibrator 的温度安全
# 夹取下界 TEMPERATURE_THRESHOLD_MIN=60（校准出的 max_temperature 阈值永远 ≥60），从而
# 无传感器设备在路由侧永远落入「温度安全」区间，与「假设正常温度、热降频由折扣 EMA 兜底」一致。
DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C = 40.0
DEFAULT_SIGNAL_WHEN_UNKNOWN = 1.0


def to_device_state(
    sample: TelemetrySample,
    *,
    deployed_models: tuple[str, ...],
    model_busy: Mapping[str, bool] | None = None,
) -> DeviceState:
    """把原始快照组装成路由侧 :class:`DeviceState`（拿不到的指标回填保守默认）。

    原始 ``TelemetrySample`` 保留 ``None`` 透明可查；这里只在路由接口要求 float 时回填。
    """
    deployed = tuple(deployed_models)
    busy = dict(model_busy) if model_busy is not None else {m: False for m in deployed}
    return DeviceState(
        device_id=sample.device_id,
        online=True,  # 刚采到该设备 → 在线
        memory_available_gb=sample.memory_available_gb,
        battery_pct=(
            sample.battery_pct
            if sample.battery_pct is not None
            else DEFAULT_BATTERY_WHEN_UNKNOWN_PCT
        ),
        temperature_c=(
            sample.temperature_c
            if sample.temperature_c is not None
            else DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C
        ),
        network=NetworkInfo(
            network_type=sample.network_type,
            bandwidth_mbps=sample.bandwidth_mbps,
            signal_strength=(
                sample.signal_strength
                if sample.signal_strength is not None
                else DEFAULT_SIGNAL_WHEN_UNKNOWN
            ),
        ),
        load=sample.load,
        deployed_models=deployed,
        model_busy=busy,
    )


# ---------------------------------------------------------------- 真实本机采集（psutil + netsh）


def _battery_from_sensors(battery) -> tuple[float | None, bool]:
    """psutil ``sensors_battery()`` 结果 → (battery_pct|None, power_plugged)。

    - ``None``（无电池接口）→ 视为 AC 供电；
    - 插电且 percent<=0（台式机）→ 无真实电池，返回 None。
    """
    if battery is None:
        return None, True
    plugged = bool(getattr(battery, "power_plugged", False))
    percent = float(getattr(battery, "percent", 0))
    if plugged and percent <= 0:
        return None, True  # 台式机：percent=0 且插电 = 无电池
    return percent, plugged


def _temperature_from_sensors(ps) -> float | None:
    """读温度传感器；平台不支持（如 Windows）或读不到 → None（不造假）。"""
    getter = getattr(ps, "sensors_temperatures", None)
    if getter is None:
        return None
    try:
        sensors = getter()
    except Exception:  # noqa: BLE001 - 平台不支持/读失败 → 诚实 None
        return None
    if not sensors:
        return None
    temps = [
        float(t.current)
        for entries in sensors.values()
        for t in entries
        if getattr(t, "current", None) is not None
    ]
    return max(temps) if temps else None


def _is_wireless(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("wlan", "wi-fi", "wireless", "802.11"))


def _active_nic(ps) -> tuple[str, float]:
    """找第一块「up 且有速率」的非回环网卡 → (network_type, bandwidth_mbps)。"""
    stats = getattr(ps, "net_if_stats", lambda: {})()
    try:
        items = stats.items()
    except Exception:  # noqa: BLE001
        return "ethernet", 0.0
    for name, snic in items:
        if "loopback" in name.lower():
            continue
        if getattr(snic, "isup", False) and getattr(snic, "speed", 0) > 0:
            ntype = "WiFi" if _is_wireless(name) else "ethernet"
            return ntype, float(snic.speed)
    return "ethernet", 0.0


def _read_wlan_signal() -> float | None:
    """Windows 下用 ``netsh wlan show interfaces`` 真实读 WLAN 信号百分比。

    失败/非 Windows/无 WLAN → 返回 ``None``（有线链路本无「信号」概念）。
    """
    try:
        proc = subprocess.run(
            ["netsh", "wlan", "show", "interfaces"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except Exception:  # noqa: BLE001 - 读不到信号 → 诚实 None
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if "signal" in line.lower() and "%" in line:
            digits = "".join(ch for ch in line.split(":", 1)[-1] if ch.isdigit())
            if digits:
                return min(1.0, float(digits) / 100.0)
    return None


class SystemTelemetrySource:
    """真实读本机状态（psutil 内存/电量/负载/网卡 + ``netsh`` WLAN 信号）。

    ``psutil_module`` / ``read_signal`` 可注入 fake 供单测确定性验证映射逻辑；
    默认真实 psutil + 真实 ``netsh``。CPU 负载用 ``cpu_percent(interval=None)``
    （相对上次调用的真实占用，``__init__`` 先 prime 一次避免首读 0）。
    """

    def __init__(
        self,
        device_id: str,
        *,
        psutil_module=None,
        read_signal: Callable[[], float | None] | None = None,
    ) -> None:
        self._device_id = device_id
        self._ps = psutil_module if psutil_module is not None else psutil
        self._read_signal = read_signal if read_signal is not None else _read_wlan_signal
        # prime CPU 百分比基准（首次 cpu_percent(interval=None) 恒为 0）。
        self._ps.cpu_percent(interval=None)

    def sample(self) -> TelemetrySample:
        vm = self._ps.virtual_memory()
        battery_pct, plugged = _battery_from_sensors(self._ps.sensors_battery())
        temperature = _temperature_from_sensors(self._ps)
        ntype, bandwidth = _active_nic(self._ps)
        signal = self._read_signal()
        load = self._ps.cpu_percent(interval=None) / 100.0
        return TelemetrySample(
            device_id=self._device_id,
            timestamp=time.monotonic(),
            memory_available_gb=float(vm.available) / (2**30),
            battery_pct=battery_pct,
            power_plugged=plugged,
            temperature_c=temperature,
            network_type=ntype,
            bandwidth_mbps=bandwidth,
            signal_strength=signal,
            load=_clamp(load, 0.0, 1.0),
        )


# ---------------------------------------------------------------- 轻量模拟设备（真实状态机）


class SimulatedDeviceTelemetrySource:
    """轻量**模拟设备**：内部状态机真实演化，非静态 mock（工单允许的「模拟设备数值」）。

    每次 ``sample()`` 推进一个 tick：电量缓降、负载随机游走、温度随负载起伏、内存波动、
    信号抖动。注入 ``seed`` 可复现。真实异构设备（M3 后期）替换本类即可，上层采集/校准不变。
    """

    def __init__(
        self,
        device_id: str,
        *,
        network_type: str = "sparklink",
        bandwidth_mbps: float = 20.0,
        seed: int = 0,
        battery_start: float = 90.0,
        battery_drain_per_tick: float = 0.5,
        temp_base: float = 40.0,
    ) -> None:
        self._device_id = device_id
        self._network_type = network_type
        self._bandwidth = bandwidth_mbps
        self._rng = random.Random(seed)
        self._battery = battery_start
        self._load = 0.4
        self._temperature = temp_base
        self._memory = 8.0
        self._signal = 0.9
        self._drain = battery_drain_per_tick

    def sample(self) -> TelemetrySample:
        self._battery = max(5.0, self._battery - self._drain * (0.5 + self._rng.random()))
        self._load = _clamp(self._load + self._rng.uniform(-0.15, 0.15), 0.05, 0.95)
        # 负载高 → 温度上升（热降频的诱因）；低负载缓慢回落。
        self._temperature = _clamp(
            self._temperature + (self._load - 0.4) * 8.0 + self._rng.uniform(-1.0, 1.0),
            30.0,
            100.0,
        )
        self._memory = _clamp(
            self._memory + self._rng.uniform(-1.0, 1.0) - (self._load - 0.4) * 2.0,
            0.5,
            16.0,
        )
        self._signal = _clamp(self._signal + self._rng.uniform(-0.05, 0.05), 0.3, 1.0)
        return TelemetrySample(
            device_id=self._device_id,
            timestamp=time.monotonic(),
            memory_available_gb=self._memory,
            battery_pct=self._battery,
            power_plugged=False,
            temperature_c=self._temperature,
            network_type=self._network_type,
            bandwidth_mbps=self._bandwidth,
            signal_strength=self._signal,
            load=self._load,
        )


# ---------------------------------------------------------------- 心跳 + 实时查


class TelemetryCollector:
    """心跳采集 + 实时查：周期 ``heartbeat()`` 刷新各源快照缓存，``latest()`` 取最近一次。

    真正的「心跳定时」由部署层驱动（周期调 ``heartbeat()``，与 M3-② ``MeshDeviceRegistry``
    的 ``discover()`` 同款约定）；本类只给原语。
    """

    def __init__(self, sources: Mapping[str, TelemetrySource]) -> None:
        self._sources = dict(sources)
        self._latest: dict[str, TelemetrySample] = {}

    @property
    def device_ids(self) -> tuple[str, ...]:
        return tuple(self._sources)

    def heartbeat(self) -> None:
        """真实读一次所有设备的源，刷新缓存。"""
        for device_id, source in self._sources.items():
            self._latest[device_id] = source.sample()

    def latest(self, device_id: str) -> TelemetrySample:
        """最近一次心跳采到的快照（未心跳则 ``KeyError``）。"""
        return self._latest[device_id]

    def snapshots(self) -> dict[str, TelemetrySample]:
        """全部设备最近一次快照（副本）。"""
        return dict(self._latest)


# ---------------------------------------------------------------- DeviceRegistry（真实采集）


class LiveDeviceRegistry:
    """M3 ``DeviceRegistry`` 真机实现：采集值进 ``query()``（替换 M1 静态表数值）。

    ``query()`` 返回最近一次心跳采集组装成的 ``DeviceState`` 列表；``discover()`` 先
    ``heartbeat()`` 再查。``profiles`` 是 ``device_id → 其服务的画像 id``（复用
    ``real_env.EDGE_DEVICE_PROFILES``）；``model_busy`` 可注入（默认全空闲，占用标记由
    agent 本地锁抽象承担，见 agent.py）。
    """

    def __init__(
        self,
        collector: TelemetryCollector,
        profiles: Mapping[str, str],
        model_busy: Mapping[str, Mapping[str, bool]] | None = None,
    ) -> None:
        self._collector = collector
        self._profiles = dict(profiles)
        self._busy = {d: dict(m) for d, m in (model_busy or {}).items()}

    def query(self) -> list[DeviceState]:
        """把最近一次心跳的采集值组装成 DeviceState 列表（含部署画像 + busy 标记）。"""
        states: list[DeviceState] = []
        for device_id in self._collector.device_ids:
            profile_id = self._profiles.get(device_id)
            if profile_id is None:
                continue  # 未 reconcile 到画像的设备不参与路由
            try:
                sample = self._collector.latest(device_id)
            except KeyError:
                # 已 reconcile 但尚未心跳（无快照）的设备：跳过而非 KeyError 击穿
                # query()（m16）；discover() 会先 heartbeat，query() 也可能在心跳前被调。
                continue
            busy = self._busy.get(device_id)
            states.append(
                to_device_state(
                    sample,
                    deployed_models=(profile_id,),
                    model_busy=busy,
                )
            )
        return states

    def discover(self) -> list[DeviceState]:
        """先真实心跳采集再查（发现 = 刷新 + 返回当前设备状态）。"""
        self._collector.heartbeat()
        return self.query()


# ---------------------------------------------------------------- 设备折扣 EMA 校准


def output_tps_from_run(output_tokens: int, latency_ms: float) -> float:
    """把一次真实推理观测换算成本端实测输出速度（token/s）。

    口径：只按**输出** token 换算（折扣口径取舍见 :class:`DiscountEMA`；输入速度未单独
    刻折扣，后续可拆输入/输出两维）。
    """
    if latency_ms <= 0:
        return 0.0
    return float(output_tokens) / (latency_ms / 1000.0)


def _default_standard_tps(model_id: str) -> float:
    """画像标准输出速度：默认取 config.MODEL_PROFILES 的实测 output_tps。"""
    import config

    profile = config.MODEL_PROFILES.get(model_id)
    return float(profile.output_tps) if profile is not None else 1.0


# 折扣 d = 实测速度 ÷ 标准速度 的**上限**：实测不会稳定超过标准 2×（异常值/量纲错误
# 会把 d 顶爆进而扭曲排序），夹到 [0, MAX_DISCOUNT_RATIO]（m17）。
MAX_DISCOUNT_RATIO = 2.0


class DiscountEMA:
    """设备折扣 d = 本端实测输出速度 ÷ 画像标准输出速度，EMA 平滑（§2④ 校准）。

    - :meth:`set_initial`：**初始加载测**——设备首次加载该画像时测一次速度，设 d0；
    - :meth:`observe`：**运行时刻记录**——每次真实推理观测速度，EMA 向实测值靠拢；
    - 热降频时实测速度下降 → d 随之下降（§4「设备折扣 EMA 能否跟上热降频」验证核心）。

    口径取舍（架构符合性审视 D4）：折扣**只按输出 token/s** 标定——§5 处理时延 = 输入 +
    输出两维，本类未对输入速度单独刻折扣。M1 无折扣实采、默认 d=1.0，属可后续补全的
    建模选择；M3 真机实采时可拆「输入 / 输出」两维折扣，或按「输入+输出处理时延」合成
    单一折扣再注入排序。

    平滑系数 ``alpha=0.3``（架构符合性审视 D5）：§5.1 示例「α 取小，如 0.1」非硬值；
    0.3 仍属「取小」，EMA 半衰期 ≈2 次观测（0.1 ≈7 次），更快跟上热降频，又不追瞬时
    波动（热降频验证见 ``tests/test_real_telemetry.py::test_discount_ema_tracks_thermal_throttling_decay``）。

    实现 :class:`agent.DiscountFn` 签名（``(device_id, model_id) -> float``），可直接传给
    :class:`agent.InstanceSelector(discount=...)``；未观测到的 (device, model) 回默认折扣。
    """

    def __init__(
        self,
        *,
        alpha: float = 0.3,
        standard_tps: Callable[[str], float] | None = None,
        default_discount: float = 1.0,
    ) -> None:
        self._alpha = alpha
        self._standard_tps = standard_tps if standard_tps is not None else _default_standard_tps
        self._default = default_discount
        self._ema: dict[tuple[str, str], float] = {}

    def _ratio(self, model_id: str, measured_output_tps: float) -> float:
        standard = self._standard_tps(model_id)
        if standard <= 0:
            return self._default
        if not math.isfinite(measured_output_tps) or measured_output_tps <= 0:
            # 实测无效/非正（NaN/负/0）：设备无可用吞吐 → 折扣 0，不再返负或 NaN ratio。
            return 0.0
        return min(MAX_DISCOUNT_RATIO, measured_output_tps / standard)

    def set_initial(self, device_id: str, model_id: str, measured_output_tps: float) -> float:
        """初始加载测：设 d0 = 实测速度 / 标准速度，返回 d0。"""
        d0 = self._ratio(model_id, measured_output_tps)
        self._ema[(device_id, model_id)] = d0
        return d0

    def observe(self, device_id: str, model_id: str, measured_output_tps: float) -> float:
        """运行时刻记录：EMA 更新，返回更新后的 d。"""
        ratio = self._ratio(model_id, measured_output_tps)
        key = (device_id, model_id)
        previous = self._ema.get(key)
        if previous is None:
            updated = ratio  # 首次观测等价初始加载
        else:
            updated = self._alpha * ratio + (1.0 - self._alpha) * previous
        self._ema[key] = updated
        return updated

    def discount(self, device_id: str, model_id: str) -> float:
        """当前折扣 d（未观测到 → 默认折扣）。"""
        return self._ema.get((device_id, model_id), self._default)

    __call__ = discount  # DiscountFn 兼容


# ---------------------------------------------------------------- 可用性阈值校准


@dataclass(frozen=True, slots=True)
class Thresholds:
    """校准后的可用性阈值（直接喂 :class:`agent.InstanceSelector` 的对应参数）。"""

    min_memory_gb: float
    min_battery_pct: float
    max_temperature_c: float
    max_load: float


# 阈值校准的夹取边界（工程安全上下限，非数据导出——分位点数据化后夹到安全区间）。
MEMORY_THRESHOLD_MIN = 1.0
MEMORY_THRESHOLD_MAX = 8.0
BATTERY_THRESHOLD_MIN = 10.0
BATTERY_THRESHOLD_MAX = 30.0
# 温度阈值安全夹取区间 [60, 95]：与 DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C=40 的关系见其注释
# （无传感器设备的 40℃ 恒低于该下界 → 恒判安全）。
TEMPERATURE_THRESHOLD_MIN = 60.0
TEMPERATURE_THRESHOLD_MAX = 95.0
LOAD_THRESHOLD_MIN = 0.5
LOAD_THRESHOLD_MAX = 0.95


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _percentile(sorted_values: list[float], q: float) -> float:
    """nearest-rank 百分位（``sorted_values`` 已升序，非空）。"""
    n = len(sorted_values)
    idx = math.ceil(q * n) - 1
    idx = max(0, min(idx, n - 1))
    return sorted_values[idx]


class ThresholdCalibrator:
    """用真实采集的运行包络校准可用性阈值，替换 M1 经验值（§2④）。

    - 下界（``min_memory_gb`` / ``min_battery_pct``）= 观测的 ``min_quantile`` 分位；
    - 上界（``max_temperature_c`` / ``max_load``）= 观测的 ``max_quantile`` 分位；
    - 分位点再夹到工程安全区间（:data:`*_THRESHOLD_*` 常量）。

    ``observe()`` 收路由侧 :class:`DeviceState`（与可用性过滤消费的是同一份值）；
    ``calibrate()`` 汇总全部观测（或 ``device_id`` 指定单设备）；样本不足 ``min_samples``
    时返回 ``None``（不假装校准好了）。
    """

    def __init__(
        self,
        *,
        min_quantile: float = 0.10,
        max_quantile: float = 0.90,
        min_samples: int = 5,
    ) -> None:
        self._min_q = min_quantile
        self._max_q = max_quantile
        self._min_samples = min_samples
        self._observations: dict[str, list[DeviceState]] = {}

    def observe(self, state: DeviceState) -> None:
        """记录一次设备状态观测（按 device_id 分组）。"""
        self._observations.setdefault(state.device_id, []).append(state)

    def _states(self, device_id: str | None) -> list[DeviceState]:
        if device_id is not None:
            return self._observations.get(device_id, [])
        return [s for group in self._observations.values() for s in group]

    def calibrate(self, device_id: str | None = None) -> Thresholds | None:
        """校准阈值；样本不足返回 ``None``。"""
        states = self._states(device_id)
        if len(states) < self._min_samples:
            return None
        memories = sorted(s.memory_available_gb for s in states)
        batteries = sorted(s.battery_pct for s in states)
        temperatures = sorted(s.temperature_c for s in states)
        loads = sorted(s.load for s in states)
        return Thresholds(
            min_memory_gb=_clamp(
                _percentile(memories, self._min_q), MEMORY_THRESHOLD_MIN, MEMORY_THRESHOLD_MAX
            ),
            min_battery_pct=_clamp(
                _percentile(batteries, self._min_q), BATTERY_THRESHOLD_MIN, BATTERY_THRESHOLD_MAX
            ),
            max_temperature_c=_clamp(
                _percentile(temperatures, self._max_q),
                TEMPERATURE_THRESHOLD_MIN,
                TEMPERATURE_THRESHOLD_MAX,
            ),
            max_load=_clamp(
                _percentile(loads, self._max_q), LOAD_THRESHOLD_MIN, LOAD_THRESHOLD_MAX
            ),
        )


__all__ = [
    "TelemetrySample",
    "TelemetrySource",
    "SystemTelemetrySource",
    "SimulatedDeviceTelemetrySource",
    "TelemetryCollector",
    "LiveDeviceRegistry",
    "to_device_state",
    "DEFAULT_BATTERY_WHEN_UNKNOWN_PCT",
    "DEFAULT_TEMPERATURE_WHEN_UNKNOWN_C",
    "DEFAULT_SIGNAL_WHEN_UNKNOWN",
    "DiscountEMA",
    "output_tps_from_run",
    "Thresholds",
    "ThresholdCalibrator",
]
