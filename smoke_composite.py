"""M3.5-③ 复合调用冒烟：真实云 API 跑通「并行 proposer → aggregator 综合」（操作者验证用）。

用 M1 云侧 3 个模型当 proposer（strong + medium + weak），strong 当 aggregator，
跑通一整条复合调用（不 mock，真实调 API，密钥读 ``~/.agentrouter/secrets.json``）。

用法（在 ~/.agentrouter/secrets.json 就绪后）：:

    python smoke_composite.py "请用一句话解释什么是模型路由"

说明：复合实例需要 k+1 台**互不相同**的设备（3 proposer + 1 aggregator = 4 台），
且 aggregator 复用 strong 画像 → 需 2 台 strong 设备。这里构造 4 台虚拟设备模拟
M1 设备退化，channel 把设备映射回云画像后交 :class:`device_env.CloudModelExecutor`
真实调 API（M1 不真跨设备，只走云 API）。
"""

from __future__ import annotations

import sys

import config
from agent import Agent, InstanceSelector
from device_env import CloudModelExecutor, UnknownDeviceError
from interfaces import DeviceState, NetworkInfo

# 设备 → 云画像映射（复合实例需 strong×2 + medium + weak 共 4 台互不相同设备）。
DEVICE_TO_MODEL: dict[str, str] = {
    "device-strong-1": config.MODEL_TIERS["strong"].id,
    "device-strong-2": config.MODEL_TIERS["strong"].id,
    "device-medium": config.MODEL_TIERS["medium"].id,
    "device-weak": config.MODEL_TIERS["weak"].id,
}


class SmokeChannel:
    """按设备→画像映射调 :class:`CloudModelExecutor`（真实云 API）。"""

    def __init__(self, mapping: dict[str, str], executor: CloudModelExecutor) -> None:
        self._mapping = mapping
        self._executor = executor

    def call(self, device_id: str, model_id: str, ctx: str) -> tuple[str, float]:
        mapped = self._mapping.get(device_id)
        if mapped is None:
            raise UnknownDeviceError(device_id)
        return self._executor.execute(mapped, ctx)


class SmokeRegistry:
    """返回 4 台在线、部署对应云画像、模型空闲的虚拟设备。"""

    def __init__(self, devices: tuple[DeviceState, ...]) -> None:
        self._devices = list(devices)

    def query(self) -> list[DeviceState]:
        return list(self._devices)

    def discover(self) -> list[DeviceState]:
        return list(self._devices)


def _build_registry() -> SmokeRegistry:
    devices: list[DeviceState] = []
    for device_id, model_id in DEVICE_TO_MODEL.items():
        devices.append(
            DeviceState(
                device_id=device_id,
                online=True,
                memory_available_gb=8.0,
                battery_pct=80.0,
                temperature_c=40.0,
                network=NetworkInfo("WiFi", 100.0, 0.8),
                load=0.3,
                deployed_models=(model_id,),
                model_busy={model_id: False},
            )
        )
    return SmokeRegistry(tuple(devices))


def main() -> None:
    query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "请用一句话解释什么是模型路由（model routing）。"
    )
    executor = CloudModelExecutor()
    selector = InstanceSelector(_build_registry(), profiles=config.MODEL_PROFILES)
    agent = Agent(selector, SmokeChannel(DEVICE_TO_MODEL, executor), executor)

    _, (output, latency) = agent.run([config.MOA_ID], query)
    print(f"[复合调用完成] 总延迟 {latency:.0f}ms（3 proposer 并行 + 1 aggregator）")
    print("=" * 60)
    print(output)


if __name__ == "__main__":
    main()