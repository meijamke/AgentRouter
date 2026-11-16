"""M1 v7 · 完整训练 + benchmark 帕累托前沿评测（真实 API）。"""
from __future__ import annotations
import torch

from answer_table import AnswerTable
from benchmark import Benchmark
from config import MODELS, PROFILES
from context_encoder import context_features
from router import Router
from train import train_router


def evaluate_pareto(table: AnswerTable, tasks: list, router: Router = None) -> None:
    """评测每个模型 + 路由器的（质量=成功率，延迟=平均延迟），打印帕累托。"""
    print("\n=== 帕累托前沿评测（质量=成功率，延迟=平均 ms）===")

    # 1. 每个模型的基线
    print("\n[各模型基线]")
    per_model = {}
    for m in MODELS:
        succ, lat, n = 0, 0.0, 0
        for task in tasks:
            for si in range(len(task.steps)):
                correct, latency, _speed = table.table[task.task_id][si][m.profile_id]
                succ += int(correct); lat += latency; n += 1
        per_model[m.profile_id] = (succ / n, lat / n)
        print(f"  {m.profile_id:30s} 成功率={succ/n:.3f}  平均延迟={lat/n:.1f}ms")

    # 2. 路由器（top-1）
    if router is not None:
        print("\n[路由器 top-1 策略]")
        succ, lat, n = 0, 0.0, 0
        for task in tasks:
            for si in range(len(task.steps)):
                ctx = context_features(task, si)
                ranked = router.rank(ctx)
                top = ranked[0]
                correct, latency, _speed = table.table[task.task_id][si][top]
                succ += int(correct); lat += latency; n += 1
        print(f"  路由器 top-1        成功率={succ/n:.3f}  平均延迟={lat/n:.1f}ms")

    # 3. oracle（每步选最快的正确模型）
    print("\n[oracle（每步选最快且正确的模型）]")
    succ, lat, n = 0, 0.0, 0
    for task in tasks:
        for si in range(len(task.steps)):
            best = None
            for m in MODELS:
                correct, latency, _speed = table.table[task.task_id][si][m.profile_id]
                if correct and (best is None or latency < best[1]):
                    best = (m.profile_id, latency)
            if best:
                succ += 1; lat += best[1]
            n += 1
    print(f"  oracle              成功率={succ/n:.3f}  平均延迟={lat/n:.1f}ms")


def main(num_tasks: int = 9, mock: bool = False):
    torch.manual_seed(0)
    bench = Benchmark(seed=42)
    tasks = [bench.sample_task(f"t{i}") for i in range(num_tasks)]

    print(f"=== ① 建离线答案表（{'mock' if mock else '真实 API'}）===")
    table = AnswerTable()
    table.build(tasks, mock=mock, verbose=not mock)

    print("\n=== ② 训练路由器（监督排序）===")
    router = Router()
    train_router(router, table, tasks, epochs=40, verbose=True)

    print("\n=== ③ 路由器排序示例 ===")
    for task in tasks[:3]:
        for si in range(min(1, len(task.steps))):
            ctx = context_features(task, si)
            ranked = router.rank(ctx)
            print(f"  {task.task_id} [{task.difficulty}/{task.exec_type}] 排序: {ranked}")

    evaluate_pareto(table, tasks, router)
    print("\nDONE —— M1 完整流程跑通")


if __name__ == "__main__":
    import sys
    mock = "--mock" in sys.argv
    num = int(sys.argv[sys.argv.index("--num") + 1]) if "--num" in sys.argv else 9
    main(num_tasks=num, mock=mock)