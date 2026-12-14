"""实例选择层复合实例（工单 M3.5-②）单测。

复合画像的实例 = 一组设备：proposer 各占一台 + aggregator 占一台。
覆盖：复合实例选中 / 可用性过滤（全部可用 + 全 idle）/ 多设备锁 / 回退下一个实例，
以及「组内设备互不相同」「aggregator 复用 proposer 模型时仍需独立设备」。

只验控制流（fake registry 注入，无网络无密钥），不验设备选择语义。
"""

from __future__ import annotations

import pytest

from agent import DeviceAssignment, InstanceSelector, Selection
from interfaces import DeviceState, NetworkInfo
from schema import KIND_COMPOSITE, ModelProfile

MODEL_A = "model:a:v1"
MODEL_B = "model:b:v1"
MODEL_C = "model:c:v1"
COMPOSITE = "moa:a+b+c"


# ------------------------------------------------------------------ fake 注入


def make_device(device_id: str, *model_ids: str, **overrides) -> DeviceState:
    """组装一台默认健康、部署了 ``model_ids`` 的设备，可覆盖任意字段。"""
    base: dict = {
        "device_id": device_id,
        "online": True,
        "memory_available_gb": 8.0,
        "battery_pct": 80.0,
        "temperature_c": 40.0,
        "network": NetworkInfo("WiFi", 100.0, 0.8),
        "load": 0.3,
        "deployed_models": tuple(model_ids),
        "model_busy": {m: False for m in model_ids},
    }
    base.update(overrides)
    return DeviceState(**base)


def make_composite_profile(
    composite_id: str = COMPOSITE,
    proposers: tuple[str, ...] = (MODEL_A, MODEL_B),
    aggregator: str = MODEL_C,
) -> ModelProfile:
    """构造一个复合画像（虚拟画像，无单模型 API/endpoint，进设备组绑定）。"""
    return ModelProfile(
        id=composite_id,
        tier="composite",
        api_model="",
        endpoint="",
        input_tps=60.0,
        output_tps=60.0,
        param_b=0.0,
        kind=KIND_COMPOSITE,
        proposers=proposers,
        aggregator=aggregator,
    )


class FakeRegistry:
    """记录 query() 调用次数，回传一份新 list（不共享可变引用）。"""

    def __init__(self, *devices: DeviceState) -> None:
        self._devices = list(devices)
        self.query_count = 0

    def query(self) -> list[DeviceState]:
        self.query_count += 1
        return list(self._devices)


class FakeClock:
    """可控单调钟，测试租约超时用。"""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ------------------------------------------------------------------ 复合实例选中


def test_select_composite_returns_group_of_devices():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    selection = selector.select([COMPOSITE])

    assert selection.is_composite is True
    assert selection.is_cloud is False
    assert selection.model_id == COMPOSITE  # 复合画像 id，不是单设备画像
    assert selection.device_id is None  # 复合实例无单台设备
    assert selection.assignments == (
        DeviceAssignment("proposer", MODEL_A, "device-a"),
        DeviceAssignment("proposer", MODEL_B, "device-b"),
        DeviceAssignment("aggregator", MODEL_C, "device-c"),
    )
    assert selection.device_ids == ("device-a", "device-b", "device-c")


def test_select_composite_falls_through_when_group_incomplete():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A),
            make_device("device-b", MODEL_B),
            # 无 MODEL_C 设备 → 复合实例组不齐，试下一个画像。
        ),
        profiles={COMPOSITE: profile},
    )

    selection = selector.select([COMPOSITE, MODEL_A])

    assert selection == Selection(MODEL_A, "device-a")  # 复合画像跳过 → 命中单模型


def test_profiles_do_not_affect_single_model_selection():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(make_device("device-a", MODEL_A)),
        profiles={COMPOSITE: profile},
    )

    assert selector.select([MODEL_A]) == Selection(MODEL_A, "device-a")


# ------------------------------------------------------------------ 可用性过滤（全部可用 + 全 idle）


def test_composite_excludes_when_aggregator_busy():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C, model_busy={MODEL_C: True}),
        ),
        profiles={COMPOSITE: profile},
    )

    assert selector.select([COMPOSITE]) == Selection.cloud()


def test_composite_excludes_when_proposer_insufficient_memory():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A, memory_available_gb=1.0),  # 低于 4.0 下限
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    assert selector.select([COMPOSITE]) == Selection.cloud()


def test_composite_excludes_when_proposer_offline():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A, online=False),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    assert selector.select([COMPOSITE]) == Selection.cloud()


# ------------------------------------------------------------------ 组内设备互不相同


def test_composite_distinct_devices_when_aggregator_reuses_model():
    # aggregator 复用 MODEL_A（与一个 proposer 同模型）→ 仍需两台 MODEL_A 设备。
    profile = make_composite_profile(proposers=(MODEL_A, MODEL_B), aggregator=MODEL_A)
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a1", MODEL_A),
            make_device("device-a2", MODEL_A),
            make_device("device-b", MODEL_B),
        ),
        profiles={COMPOSITE: profile},
    )

    selection = selector.select([COMPOSITE])

    assert selection.assignments == (
        DeviceAssignment("proposer", MODEL_A, "device-a1"),
        DeviceAssignment("proposer", MODEL_B, "device-b"),
        DeviceAssignment("aggregator", MODEL_A, "device-a2"),
    )
    assert len(set(selection.device_ids)) == 3


def test_composite_backtracks_when_device_already_taken():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-multi", MODEL_A, MODEL_B, MODEL_C),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    selection = selector.select([COMPOSITE])

    # proposer A 只有 device-multi 可部署 → 占掉；B 落到 device-b，C 落到 device-c。
    assert selection.assignments == (
        DeviceAssignment("proposer", MODEL_A, "device-multi"),
        DeviceAssignment("proposer", MODEL_B, "device-b"),
        DeviceAssignment("aggregator", MODEL_C, "device-c"),
    )


# ------------------------------------------------------------------ 多设备锁


def test_composite_locks_all_devices_and_picks_next_group():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("a1", MODEL_A), make_device("a2", MODEL_A),
            make_device("b1", MODEL_B), make_device("b2", MODEL_B),
            make_device("c1", MODEL_C), make_device("c2", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    first = selector.select([COMPOSITE])
    second = selector.select([COMPOSITE])

    assert first.assignments == (
        DeviceAssignment("proposer", MODEL_A, "a1"),
        DeviceAssignment("proposer", MODEL_B, "b1"),
        DeviceAssignment("aggregator", MODEL_C, "c1"),
    )
    # 第一组三台全部加锁 → 第二次选到第二组（互不相同）。
    assert second.assignments == (
        DeviceAssignment("proposer", MODEL_A, "a2"),
        DeviceAssignment("proposer", MODEL_B, "b2"),
        DeviceAssignment("aggregator", MODEL_C, "c2"),
    )
    assert set(first.device_ids).isdisjoint(set(second.device_ids))


def test_composite_lease_timeout_releases_all_devices():
    clock = FakeClock()
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
        lease_seconds=300.0,
        clock=clock,
    )

    assert selector.select([COMPOSITE]).is_composite
    assert selector.select([COMPOSITE]).is_cloud  # 整组仍在租约内 → 无第二个实例

    clock.t += 301.0  # 租约全组超时
    assert selector.select([COMPOSITE]).is_composite


def test_composite_release_instance_unlocks_group():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("device-a", MODEL_A),
            make_device("device-b", MODEL_B),
            make_device("device-c", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    first = selector.select([COMPOSITE])
    assert selector.select([COMPOSITE]).is_cloud  # 整组加锁 → 无第二个实例

    selector.release_instance(first)
    again = selector.select([COMPOSITE])
    assert again.assignments == (
        DeviceAssignment("proposer", MODEL_A, "device-a"),
        DeviceAssignment("proposer", MODEL_B, "device-b"),
        DeviceAssignment("aggregator", MODEL_C, "device-c"),
    )


# ------------------------------------------------------------------ 回退下一个实例


def test_composite_failover_to_next_instance_on_failure():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("a1", MODEL_A), make_device("a2", MODEL_A),
            make_device("b1", MODEL_B), make_device("b2", MODEL_B),
            make_device("c1", MODEL_C), make_device("c2", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    first = selector.select([COMPOSITE])
    selector.mark_instance_failed(first)
    second = selector.select([COMPOSITE])

    assert first.assignments[2].device_id == "c1"
    # 整组失败 → 回退到下一组（第一组三台全部被排除）。
    assert second.assignments == (
        DeviceAssignment("proposer", MODEL_A, "a2"),
        DeviceAssignment("proposer", MODEL_B, "b2"),
        DeviceAssignment("aggregator", MODEL_C, "c2"),
    )


def test_composite_failover_exhausts_and_goes_cloud():
    profile = make_composite_profile()
    selector = InstanceSelector(
        FakeRegistry(
            make_device("a1", MODEL_A), make_device("a2", MODEL_A),
            make_device("b1", MODEL_B), make_device("b2", MODEL_B),
            make_device("c1", MODEL_C), make_device("c2", MODEL_C),
        ),
        profiles={COMPOSITE: profile},
    )

    first = selector.select([COMPOSITE])
    second = selector.select([COMPOSITE])
    selector.mark_instance_failed(first)
    selector.mark_instance_failed(second)

    assert selector.select([COMPOSITE]) == Selection.cloud()