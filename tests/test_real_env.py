"""M3-③ real_env.py 三接口真机接线单测（注入 fake executor，无网络无真实模型，只验控制流）。

覆盖：
- ``EDGE_DEVICE_PROFILES``：device-weak/medium/strong 各服务一个 router 画像 id；
- ``edge_device_state``：``deployed_models`` 填画像 id、network 换星闪、busy 键为画像 id；
- ``EdgeProfileExecutor``：router 画像 id → 设备绑定本地模型名 → 底层 executor 执行；
- ``build_mesh_node`` / ``build_edge_mesh``：装进 MeshNode，星闪发现排除自身；
- ``wire_edge_agent``：三接口真机接线复用 agent.py，跑通一条端侧路由（端侧推理 + 星闪直连）
  与「无候选 → 上云兜底」控制流。

真实端侧推理（per-device 端点，见 ``edge_env.edge_devices``）+ 真实星闪组网由 ``smoke_edge_route.py`` 单独跑，不进 pytest。
"""

from __future__ import annotations

import pytest

from device_env import UnknownDeviceError
from edge_env import EDGE_DEVICE_MODELS
from mesh_env import SparkLinkMedium
from real_env import (
    EDGE_DEVICE_PROFILES,
    EdgeProfileExecutor,
    build_edge_mesh,
    build_mesh_node,
    edge_device_state,
    wire_edge_agent,
)


# ---------------------------------------------------------------- 画像 reconcile 映射


def test_edge_device_profiles_map_three_tiers_to_profile_ids():
    assert set(EDGE_DEVICE_PROFILES) == {"device-weak", "device-medium", "device-strong"}
    assert EDGE_DEVICE_PROFILES["device-weak"] == "model:qwen2.5-7b:v1"
    assert EDGE_DEVICE_PROFILES["device-medium"] == "model:qwen2.5-32b:v1"
    assert EDGE_DEVICE_PROFILES["device-strong"] == "model:deepseek-v4.1-flash:v1"


# ---------------------------------------------------------------- 端侧真实可执行状态


def test_edge_device_state_deploys_served_profile_over_sparklink():
    state = edge_device_state("device-weak")
    assert state.device_id == "device-weak"
    assert state.online is True
    assert state.deployed_models == (EDGE_DEVICE_PROFILES["device-weak"],)
    assert state.model_busy == {EDGE_DEVICE_PROFILES["device-weak"]: False}
    assert state.network.network_type == "sparklink"  # M3 换星闪，非 WiFi/5G


def test_edge_device_state_raises_on_unknown_device():
    with pytest.raises(UnknownDeviceError):
        edge_device_state("device-ghost")


def test_edge_device_state_returns_fresh_snapshot_each_call():
    a = edge_device_state("device-medium")
    b = edge_device_state("device-medium")
    assert a is not b  # 每次返回新快照，不共享可变引用


# ---------------------------------------------------------------- reconcile 执行器


class _TaggedExecutor:
    """记录 execute 调用并回传按标签区分的输出（底层端侧推理 fake）。"""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.calls: list[tuple[str, str]] = []

    def execute(self, model_id: str, ctx) -> tuple[str, float]:
        self.calls.append((model_id, ctx))
        return (f"out:{self.tag}", 1.0)


def test_profile_executor_maps_profile_to_local_model_and_delegates():
    edge = _TaggedExecutor("edge")
    executor = EdgeProfileExecutor("device-medium", executor=edge)

    output, latency = executor.execute("model:qwen2.5-32b:v1", "ctx text")

    assert (output, latency) == ("out:edge", 1.0)
    # reconcile：router 画像 id 被映射回设备绑定的本地模型名，而非原样透传。
    assert edge.calls == [(EDGE_DEVICE_MODELS["device-medium"], "ctx text")]


def test_profile_executor_exposes_bound_local_model():
    executor = EdgeProfileExecutor("device-strong", executor=_TaggedExecutor("e"))
    assert executor.local_model == EDGE_DEVICE_MODELS["device-strong"]


def test_profile_executor_binds_device_base_url(monkeypatch):
    monkeypatch.setenv("AGENTROUTER_EDGE_BASE_URL_STRONG", "http://10.5.6.7:9999/v1/")
    executor = EdgeProfileExecutor("device-strong")  # 无注入 executor → 绑定该设备端点
    assert executor._edge._ensure_client().base_url == "http://10.5.6.7:9999/v1"


def test_profile_executor_raises_on_unknown_device():
    with pytest.raises(UnknownDeviceError):
        EdgeProfileExecutor("device-ghost", executor=_TaggedExecutor("e"))


# ---------------------------------------------------------------- 组网节点构建


def test_build_mesh_node_discovers_neighbors_excluding_self():
    medium = SparkLinkMedium()
    build_mesh_node("device-weak", medium, edge_executor=_TaggedExecutor("w"))
    node_medium = build_mesh_node("device-medium", medium, edge_executor=_TaggedExecutor("m"))
    build_mesh_node("device-strong", medium, edge_executor=_TaggedExecutor("s"))

    discovered = {s.device_id for s in node_medium.registry.discover()}
    assert discovered == {"device-weak", "device-strong"}
    assert "device-medium" not in discovered  # 扫描排除自身


def test_build_edge_mesh_builds_all_nodes():
    medium = SparkLinkMedium()
    nodes = build_edge_mesh(
        ["device-weak", "device-medium", "device-strong"],
        medium,
        edge_executor=_TaggedExecutor("shared"),
    )
    assert set(nodes) == {"device-weak", "device-medium", "device-strong"}


# ---------------------------------------------------------------- 端到端：一条端侧路由


def test_agent_runs_edge_route_over_mesh_with_profile_reconcile():
    medium = SparkLinkMedium()
    exec_weak = _TaggedExecutor("weak")
    exec_medium = _TaggedExecutor("medium")
    exec_strong = _TaggedExecutor("strong")
    nodes = {
        "device-weak": build_mesh_node("device-weak", medium, edge_executor=exec_weak),
        "device-medium": build_mesh_node("device-medium", medium, edge_executor=exec_medium),
        "device-strong": build_mesh_node("device-strong", medium, edge_executor=exec_strong),
    }
    fallback = _TaggedExecutor("fallback")

    # 本地 = device-strong；星闪发现邻居后，用三接口真机实现接线 agent.py 纯逻辑。
    local = nodes["device-strong"]
    local.registry.discover()
    _, agent = wire_edge_agent(local, edge_executor=fallback)

    ranked = list(EDGE_DEVICE_PROFILES.values())  # 弱 → 中 → 强（router 输出画像 id）
    _, (output, latency) = agent.run(ranked, "edge route ctx")

    # 命中 top 画像（弱）部署的 device-weak，星闪直连到对端执行；未上云兜底。
    assert output == "out:weak"
    assert latency == 1.0
    assert exec_weak.calls == [(EDGE_DEVICE_MODELS["device-weak"], "edge route ctx")]
    assert exec_medium.calls == []
    assert exec_strong.calls == []
    assert fallback.calls == []


def test_agent_falls_back_to_local_edge_executor_when_no_peer_deploys_profile():
    medium = SparkLinkMedium()
    nodes = {
        "device-weak": build_mesh_node("device-weak", medium, edge_executor=_TaggedExecutor("w")),
        "device-strong": build_mesh_node("device-strong", medium, edge_executor=_TaggedExecutor("s")),
    }
    fallback = _TaggedExecutor("fallback")

    local = nodes["device-strong"]
    local.registry.discover()
    _, agent = wire_edge_agent(local, edge_executor=fallback)

    # 没有任何邻居部署该画像 → 本地候选耗尽 → 上云兜底（本地端侧推理降档）。
    _, (output, _) = agent.run(["model:absent:v1"], "fallback ctx")

    assert output == "out:fallback"
    # 上云兜底同样经 reconcile：画像 id 映射回本地设备绑定的本地模型名。
    assert fallback.calls == [(EDGE_DEVICE_MODELS["device-strong"], "fallback ctx")]
