"""M1 v7 · 离线答案表：每步 GT + 实测延迟（按模型建，不含设备）。

注：真实值 V 里的"延迟"项用官方 token/s 反推的模型处理时延估算；
    云侧实测延迟是网络主导的、不代表端侧真实延迟（端侧环境未部署）。
"""
from __future__ import annotations
from benchmark import Task
from config import MODELS, PROFILES, W_Q, W_D
from device_env import execute_model

IN_TOK_EST = 20   # 估算输入 token 数
OUT_TOK_EST = 5   # 估算输出 token 数


def _judge(output: str, gt: str) -> bool:
    """归一化判对错：字符串比对 + 数字容差比对。"""
    o = output.strip().replace(" ", "").replace(",", "")
    g = gt.strip().replace(" ", "").replace(",", "")
    if o == g:
        return True
    try:
        return abs(float(o) - float(g)) < 1e-9
    except (ValueError, TypeError):
        return False


def inference_latency(model) -> float | None:
    """模型处理时延估算（秒）= 输入token/input_tps + 输出token/output_tps。

    官方 token/s 未确认时返回 None。
    """
    if model.input_tps <= 0 or model.output_tps <= 0:
        return None
    return IN_TOK_EST / model.input_tps + OUT_TOK_EST / model.output_tps


class AnswerTable:
    def __init__(self):
        # task_id -> step_idx -> model_id -> (correct, latency_ms)
        self.table: dict = {}

    def build(self, tasks: list, mock: bool = False, verbose: bool = False):
        for task in tasks:
            self.table[task.task_id] = {}
            for si, subtask in enumerate(task.steps):
                self.table[task.task_id][si] = {}
                for m in MODELS:
                    if mock:
                        correct = True          # mock 仅冒烟，无分化
                        latency = 100.0
                    else:
                        out, latency = execute_model(m.profile_id, subtask.question)
                        correct = _judge(out, subtask.answer)
                    self.table[task.task_id][si][m.profile_id] = (correct, latency)
                    if verbose:
                        print(f"  {task.task_id} step{si} {m.profile_id}: correct={correct} lat={latency:.0f}ms")

    def value(self, task_id: str, step_idx: int, model_id: str, w_q=W_Q, w_d=W_D) -> float:
        """训练用真实价值 V = w_q·correct − w_d·处理时延估算。

        官方 token/s 未确认时退化为纯质量 V = w_q·correct。
        """
        correct, _latency = self.table[task_id][step_idx][model_id]
        lat = inference_latency(PROFILES[model_id])
        if lat is None:
            return w_q * correct          # 延迟项待官方速度确认
        return w_q * correct - w_d * lat