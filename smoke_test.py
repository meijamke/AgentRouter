"""M1 v7 · 冒烟测试（mock）：benchmark → 答案表 → 训练排序 → agent 两层 fallback。"""
import torch

from agent import agent_fallback
from answer_table import AnswerTable
from benchmark import Benchmark
from config import DEVICES, REF_COMPUTE
from router import Router
from train import train_router


def make_mock_execute(table: AnswerTable):
    def mock_execute(device_id, model_id, task_id, step_idx):
        correct, _speed = table.table[task_id][step_idx][model_id]
        # 延迟 = 基础延迟 / 设备折扣（算力越强越快）
        d = next(x for x in DEVICES if x.device_id == device_id)
        discount = d.compute_spec / REF_COMPUTE
        latency = 100.0 / max(discount, 1e-6)
        return correct, latency
    return mock_execute


def main():
    torch.manual_seed(0)
    bench = Benchmark(seed=42)
    tasks = [bench.sample_task(f"t{i}") for i in range(12)]

    print("=== ① 离线答案表（每步 GT + 模型速度）===")
    table = AnswerTable()
    table.build(tasks)
    for task in tasks[:2]:
        for si in range(len(task.steps)):
            vals = {mid: table.value(task.task_id, si, mid) for mid in ["model:qwen3.8-flash:v1", "model:glm-5.3-flash:v1", "model:deepseek-v4-pro:v1"]}
            print(f"  {task.task_id} step{si} [{task.difficulty}] V={vals}")

    print("=== ② 训练路由器（监督排序）===")
    router = Router()
    train_router(router, table, tasks, epochs=30)

    print("=== ③ 路由器输出画像id排序 ===")
    from schema import StepState
    st = StepState(context="占位上下文")
    ranked = router.rank(st)
    print(f"  排序: {ranked}")

    print("=== ④ agent 两层 fallback（id → 设备列表 → 排实例 → 锁 → 调模型）===")
    execute = make_mock_execute(table)
    succ, tot = 0, 0
    for task in tasks:
        for si in range(len(task.steps)):
            obs = agent_fallback(ranked, task.task_id, si, execute)
            tot += 1
            succ += int(obs.success)
    print(f"  端到端成功率: {succ}/{tot} = {succ/tot:.2f}")

    print("\nSMOKE OK —— M1 v7 骨架跑通")


if __name__ == "__main__":
    main()