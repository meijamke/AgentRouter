"""probe：M3-④ 真实设备状态采集冒烟（**真实读本机，不进 pytest**）。

真实读本机（psutil 内存/电量/负载/网卡 + netsh WLAN 信号）做一次心跳，组装成
``DeviceState`` 进 ``LiveDeviceRegistry.query()``，再用采集的运行包络校准阈值 + 折扣 EMA。

用法：``python probe_real_telemetry.py``

说明：本机是 Windows 台式机——无电池（电量 None → 映射 100）、无温度传感器（温度 None →
映射 40，热降频由折扣 EMA 兜底）；WLAN 信号经 netsh 真实读。这些「读不到 → 诚实 None」在
原始 ``TelemetrySample`` 里透明可查，非伪造达标。
"""

from __future__ import annotations

from real_env import EDGE_DEVICE_PROFILES
from real_telemetry import (
    DiscountEMA,
    LiveDeviceRegistry,
    SimulatedDeviceTelemetrySource,
    SystemTelemetrySource,
    TelemetryCollector,
    ThresholdCalibrator,
)


def main() -> int:
    print("=== 真实本机采集（SystemTelemetrySource，psutil + netsh）===")
    # 把本机注册为三台「端侧设备」的服务源（真实读的是同一台本机；异构真机 M3 后期替换）。
    sources = {device_id: SystemTelemetrySource(device_id) for device_id in EDGE_DEVICE_PROFILES}
    collector = TelemetryCollector(sources)
    registry = LiveDeviceRegistry(collector, EDGE_DEVICE_PROFILES)

    calibrator = ThresholdCalibrator()
    for _ in range(8):
        for state in registry.discover():
            calibrator.observe(state)
            print(
                f"  {state.device_id}: mem={state.memory_available_gb:.2f}GB "
                f"battery={state.battery_pct:.0f}% temp={state.temperature_c:.0f}C "
                f"net={state.network.network_type}/{state.network.bandwidth_mbps:.0f}Mbps/"
                f"{state.network.signal_strength:.2f} load={state.load:.2f}"
            )

    thresholds = calibrator.calibrate()
    print("=== 阈值校准（真实采集运行包络）===")
    if thresholds is None:
        print("[warn] 样本不足，无法校准")
    else:
        print(
            f"  min_memory={thresholds.min_memory_gb:.2f}GB "
            f"min_battery={thresholds.min_battery_pct:.0f}% "
            f"max_temp={thresholds.max_temperature_c:.0f}C max_load={thresholds.max_load:.2f}"
        )

    print("=== 折扣 EMA（初始加载测 + 运行时刻记录）===")
    ema = DiscountEMA(alpha=0.3)
    profile = EDGE_DEVICE_PROFILES["device-strong"]
    # 标准输出速度取 config.MODEL_PROFILES 实测 output_tps；这里演示：初始加载测 1.2x 标准
    # 速度，运行时刻降频到 0.5x → EMA 跟随下降。
    import config

    std = config.MODEL_PROFILES[profile].output_tps
    d0 = ema.set_initial("device-strong", profile, std * 1.2)
    d1 = ema.observe("device-strong", profile, std * 0.5)
    print(f"  profile={profile} standard_tps={std} d0={d0:.2f} -> 降频后 d={d1:.2f}")
    print("说明: 真实设备状态采集 + 校准逻辑真实跑；温度/电量/信号读不到处诚实标注 None。")
    return 0


if __name__ == "__main__":  # pragma: no cover - 冒烟脚本入口
    raise SystemExit(main())
