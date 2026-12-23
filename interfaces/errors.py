"""共享异常类型（三接口契约的一部分，D6/D2）。

``ModelExecutionError`` / ``UnknownDeviceError`` 是 M1 模拟器（``device_env``）与
M3 真机实现（``mesh_env`` / ``edge_env`` / ``real_env`` / ``real_latency``）共用的
异常类型，故上移到 ``interfaces``（不再留在 M1 模拟器模块），消除 M3 实现对 M1
模拟器模块的反向依赖（架构符合性审视 D6）。异常非设备状态、非路由，属三接口契约的
执行语义。

``CloudNotAllowedError`` 承载实例选择层「全不可用 → 通知用户是否上云」决策点
（架构 §3.1 / §8）的语义：本地候选耗尽且上云未被允许时抛出，避免静默上云（D2）。
"""

from __future__ import annotations

from interfaces.protocols import CallFailure


class ModelExecutionError(CallFailure):
    """模型调用失败（超时/网络/鉴权/解析等，``status != "ok"``）。

    携带 ``status`` / ``latency_ms`` / ``detail``，供 agent 捕获后回实例选择层
    换下一个可用实例（§3.2 调用失败 → 换机）。
    """

    def __init__(self, model_id: str, status: str, latency_ms: float, detail: str = "") -> None:
        self.model_id = model_id
        self.status = status
        self.latency_ms = latency_ms
        self.detail = detail
        super().__init__(
            f"模型 {model_id} 调用失败（{status}，{latency_ms:.1f}ms）：{detail}"
        )


class UnknownDeviceError(KeyError):
    """``device_id`` 不在设备表里（映射失败）。"""

    def __init__(self, device_id: str) -> None:
        self.device_id = device_id
        super().__init__(f"未知设备：{device_id}")


class CloudNotAllowedError(RuntimeError):
    """本地实例候选耗尽、且上云决策点（``cloud_policy``）未获准上云。

    由 :class:`agent.Agent.run` 在「本地候选全部不可用 / 全失败 → 询问是否上云」且
    决策点返回 False 时抛出，避免「静默上云」；上层主 agent / 宿主应用据此决定如何
    回应用户（如「本地无法执行，是否允许上云？」）。
    """

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(
            f"本地实例候选耗尽，且未获准上云（cloud_policy 返回 False）；"
            f"router 首选画像 = {model_id}"
        )
