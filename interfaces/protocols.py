"""⑥a 三个可 mock 抽象接口（M1-详细设计 §5，架构 v26 §3）。

实例选择层只依赖 ``DeviceRegistry``（查设备状态）；agent 只依赖 ``ModelExecutor`` /
``RemoteChannel``（执行模型推理）。只定义协议、**不做实现**：

- M1 用模拟器（⑥b）实现；
- M3 换真机实现（星闪发现 / 端侧推理 / 星闪直连）。

协议是纯类型契约、**严禁 import 真机 / 星闪 / 锁库**；mock 实现无需继承协议，
只要结构一致（类型注解对齐）即可被接受。
"""

from __future__ import annotations

from typing import Protocol

from interfaces.device_state import DeviceState

# 传给模型的上下文：M1 为组装好的文本（系统提示词 + 主设备工具清单 + 历史 + 当前会话）。
Context = str

# 模型推理结果：tuple[输出文本, 延迟(ms)]。
InferenceResult = tuple[str, float]


class CallFailure(RuntimeError):
    """``RemoteChannel.call`` / ``ModelExecutor.execute`` 的已知执行失败类别。

    实现层（``device_env`` / ``mesh_env`` / ``edge_env`` …）把「对端执行失败 / 超时 / 网络 /
    鉴权」等**瞬态调用失败**归一为 :class:`CallFailure` 或其子类；:class:`agent.Agent`
    只捕获 :class:`CallFailure` 与 Python 内建 ``ConnectionError`` / ``TimeoutError`` 作
    换机/上云兜底。编程缺陷（``ValueError`` / ``TypeError`` 等）**不是**调用失败，应原样
    上抛，避免被吞成死循环换机。
    """


class DeviceRegistry(Protocol):
    """查设备状态（在线/资源/部署模型/busy）。实例选择层调用。

    M1 模拟器：静态 mock 设备表；M3：星闪发现 + 心跳。
    """

    def query(self) -> list[DeviceState]:
        """返回当前所有设备的实时状态。"""
        ...

    def discover(self) -> list[DeviceState]:
        """发现邻居设备，返回当前可发现的设备状态（M3-② 星闪扫描）。

        - M1 模拟器：静态表，返回同一批设备；
        - M3 真机：星闪扫描邻居广播（发现 + 心跳刷新邻居表）。
        """
        ...


class ModelExecutor(Protocol):
    """执行模型推理。agent 调用。

    M1 模拟器：调真实云侧 API；M3：端侧本地推理。
    """

    def execute(self, model_id: str, ctx: Context) -> InferenceResult:
        """用 ``model_id`` 执行推理，返回 ``(输出文本, 延迟 ms)``。"""
        ...


class RemoteChannel(Protocol):
    """跨设备调模型。agent 调用（拿 (模型id, 设备id) 后）。

    M1 模拟器：调真实云侧 API 模拟；M3：星闪直连。
    """

    def call(self, device_id: str, model_id: str, ctx: Context) -> InferenceResult:
        """跨设备调用 ``device_id`` 上的 ``model_id``，返回 ``(输出文本, 延迟 ms)``。"""
        ...