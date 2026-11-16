"""M1 v7 · agent：两层 fallback（画像id → 设备列表 → 排实例 → 锁 → 调模型）。"""
from __future__ import annotations
from config import DEVICES, PROFILES, REF_COMPUTE
from schema import StepObservation


def _device_available(d: "DeviceState") -> bool:
    """设备可用 = 在线 && 资源足 && 部署了模型。"""
    return (d.online and d.mem_free_gb >= 1.0 and d.battery_pct >= 15.0
            and d.temp_c <= 60.0 and len(d.deployed_models) > 0)


def _model_idle(d: "DeviceState", model_id: str) -> bool:
    """模型空闲 = 该设备上该模型未 busy（锁机制：占用则置 busy）。"""
    return not d.model_busy.get(model_id, False)


def _device_score(d: "DeviceState") -> float:
    """设备实例排序：设备状态 + 设备折扣 + （网络时延占位）。"""
    discount = d.compute_spec / REF_COMPUTE          # 折扣（越大越快）
    penalty = (d.load * 0.5 + (100 - d.battery_pct) * 0.001)   # 负载/电量软惩罚
    return discount - penalty


def agent_fallback(ranked_ids: list, task_id: str, step_idx: int,
                   mock_execute) -> StepObservation:
    """两层 fallback：逐个画像id → 查设备列表 → 排实例 → 锁 → 调模型。"""
    for model_id in ranked_ids:
        # 查「id → 设备列表」（该模型部署在哪些设备）
        devices = [d for d in DEVICES if model_id in d.deployed_models]
        # 排设备实例（设备状态 + 折扣 + 网络时延）
        devices.sort(key=_device_score, reverse=True)
        for d in devices:
            if not _device_available(d):
                continue
            if not _model_idle(d, model_id):
                continue
            # 锁（占用）
            d.model_busy[model_id] = True
            try:
                success, latency = mock_execute(d.device_id, model_id, task_id, step_idx)
            finally:
                d.model_busy[model_id] = False   # 释放
            return StepObservation(success=success, latency_ms=latency)
    # 全不可用 → 询问用户是否上云（M1 返回失败占位）
    return StepObservation(success=False, latency_ms=float("inf"))