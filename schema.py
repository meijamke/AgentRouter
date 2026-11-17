"""M1 v7 · 数据模型（对齐架构方案 v25）。"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class ModelProfile:
    """模型画像 = {id, 能力画像, 输入/输出速度, 参数量}。

    速度以官方公布的输入/输出 token/s 为准；参数量仅用于内存占用预估。
    注意：速度与参数量无必然线性关系，不作"弱快强慢"假设。
    """
    profile_id: str          # 云侧分配的全局唯一 id，如 "model:qwen3.8-flash:v1"
    ability: list            # per-skill 能力向量（SkillEval 认知诊断 / benchmark 实测）
    input_tps: float         # 官方输入 token/s（prefill 速度）
    output_tps: float        # 官方输出 token/s（decode 速度）
    param_b: float           # 参数量(B)，用于内存占用预估


@dataclass
class DeviceState:
    """设备状态（实时采集，不是"画像"）。"""
    device_id: str
    online: bool = True
    mem_free_gb: float = 8.0
    battery_pct: float = 80.0
    temp_c: float = 35.0
    network: str = "starflash"     # 星闪直连；上云走 wifi/cellular
    load: float = 0.0
    compute_spec: float = 1.0      # 算力规格（设备折扣 d0 的分子）
    deployed_models: list = field(default_factory=list)   # 部署的模型画像 id 列表
    model_busy: dict = field(default_factory=dict)        # {画像id: bool}


@dataclass
class StepState:
    """每步状态（路由器输入 = agent 组装的完整上下文）。"""
    context: str             # 完整上下文（系统提示词+工具清单+历史+当前会话）
    step_idx: int = 0
    lam: float = 0.5         # 偏好旋钮（质量 vs 速度）


@dataclass
class RouteOutput:
    """路由器输出 = 画像 id 排序（不含设备）。"""
    ranked_ids: list         # [画像id1, 画像id2, ...]


@dataclass
class StepObservation:
    """执行观测。"""
    success: bool
    latency_ms: float        # 实际端到端时延（→ 反推网络时延、设备折扣）