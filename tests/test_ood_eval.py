"""M3-⑨ ood_eval.py 的 OOD 评测 harness 单测（合成数据，无网络无密钥无设备）。

覆盖：
- M3-⑧ correct 判定规则 ``apply_correct_rule`` + ``routing_decision_correct``；
- 采数记录 ``normalize_record`` / ``load_run_records``（含校验）；
- 指标 ``compute_ood_metrics``（路由 vs 全用最强 vs 随机 + 上云决策率）；
- 显著性检验 ``mcnemar_paired`` / ``poisson_binomial_prob_at_least`` / ``_chi2_cdf_1df``；
- 自选开源数据集 GSM8K 适配 ``load_gsm8k_rows`` + 确定性判分 ``judge_gsm8k_answer``；
- OOD 评测集组装 ``load_execution_records``（632 执行型过滤 mtrag/qmsum）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ood_eval
from ood_eval import (
    EXECUTION_BENCHMARKS,
    OodRunRecord,
    apply_correct_rule,
    routing_decision_correct,
)


# ---------------------------------------------------------------- 判定规则（M3-⑧）


def test_apply_correct_rule_edge_executable_uses_execution_verdict():
    assert apply_correct_rule(
        edge_executable=True, routed_to_cloud=False,
        routed_outcome=True, strong_outcome=False,
    ) is True
    assert apply_correct_rule(
        edge_executable=True, routed_to_cloud=False,
        routed_outcome=False, strong_outcome=True,
    ) is False
    assert apply_correct_rule(
        edge_executable=True, routed_to_cloud=False,
        routed_outcome=None, strong_outcome=True,
    ) is None


def test_apply_correct_rule_cloud_boundary_correctly_clouded():
    # 端侧不可执行 + 正确上云 → 上云结果沿用全用最强基线。
    assert apply_correct_rule(
        edge_executable=False, routed_to_cloud=True,
        routed_outcome=None, strong_outcome=True,
    ) is True
    assert apply_correct_rule(
        edge_executable=False, routed_to_cloud=True,
        routed_outcome=None, strong_outcome=False,
    ) is False
    # 云侧未判 → 判不了。
    assert apply_correct_rule(
        edge_executable=False, routed_to_cloud=True,
        routed_outcome=None, strong_outcome=None,
    ) is None


def test_apply_correct_rule_cloud_boundary_wrongly_edged_is_failure():
    # 端侧不可执行却硬发端侧 → 客观失败，即使 operator 传了 routed_outcome=True 也覆盖为 False。
    assert apply_correct_rule(
        edge_executable=False, routed_to_cloud=False,
        routed_outcome=True, strong_outcome=True,
    ) is False


def test_routing_decision_correct():
    assert routing_decision_correct(edge_executable=True, routed_to_cloud=True) is None
    assert routing_decision_correct(edge_executable=False, routed_to_cloud=True) is True
    assert routing_decision_correct(edge_executable=False, routed_to_cloud=False) is False


# ---------------------------------------------------------------- 采数记录


def _record_row(**overrides) -> dict:
    row = {
        "record_id": "swebench__a__b",
        "benchmark": "swebench",
        "edge_executable": True,
        "routed_to_cloud": False,
        "routed_outcome": True,
        "strong_outcome": True,
        "candidate_outcomes": {"weak": False, "medium": True, "strong": True},
    }
    row.update(overrides)
    return row


def test_normalize_record_roundtrip():
    rec = ood_eval.normalize_record(_record_row())
    assert rec.record_id == "swebench__a__b"
    assert rec.benchmark == "swebench"
    assert rec.candidate_outcomes == {"weak": False, "medium": True, "strong": True}
    assert rec.routed_latency_ms is None and rec.strong_latency_ms is None


def test_normalize_record_skips_null_candidates_and_reads_latency():
    row = _record_row(
        candidate_outcomes={"weak": None, "strong": False},
        routed_latency_ms=1150.0, strong_latency_ms=880.0,
    )
    rec = ood_eval.normalize_record(row)
    # None 候选保留值 None（compute 时随机基线据此排除未采候选）。
    assert rec.candidate_outcomes == {"weak": None, "strong": False}
    assert rec.routed_latency_ms == 1150.0 and rec.strong_latency_ms == 880.0


def test_normalize_record_validation_errors():
    with pytest.raises(ValueError, match="record_id"):
        ood_eval.normalize_record(_record_row(record_id=""))
    with pytest.raises(ValueError, match="benchmark"):
        ood_eval.normalize_record(_record_row(benchmark=""))
    with pytest.raises(ValueError, match="edge_executable"):
        ood_eval.normalize_record(_record_row(edge_executable=1))
    with pytest.raises(ValueError, match="routed_outcome"):
        ood_eval.normalize_record(_record_row(routed_outcome="yes"))
    # 未知 tier 键被忽略（只认 weak/medium/strong）。
    with pytest.raises(ValueError, match="strong"):
        ood_eval.normalize_record(_record_row(candidate_outcomes={"strong": "x"}))


def test_normalize_record_latency_validation():
    # 非数值/负值/NaN 时延：带 record_id + 字段名报错，不静默接受（m6）。
    with pytest.raises(ValueError, match="routed_latency_ms"):
        ood_eval.normalize_record(_record_row(routed_latency_ms="abc"))
    with pytest.raises(ValueError, match="routed_latency_ms"):
        ood_eval.normalize_record(_record_row(routed_latency_ms=-5.0))
    with pytest.raises(ValueError, match="strong_latency_ms"):
        ood_eval.normalize_record(_record_row(strong_latency_ms=float("nan")))
    # 正常值仍可读。
    rec = ood_eval.normalize_record(_record_row(routed_latency_ms=1150.0))
    assert rec.routed_latency_ms == 1150.0


def test_load_run_records_reads_jsonl(tmp_path: Path):
    path = tmp_path / "runs.jsonl"
    path.write_text(
        "\n".join(json.dumps(_record_row(record_id=f"r{i}")) for i in range(3)) + "\n",
        encoding="utf-8",
    )
    records = ood_eval.load_run_records(path)
    assert [r.record_id for r in records] == ["r0", "r1", "r2"]
    assert all(isinstance(r, OodRunRecord) for r in records)


def test_load_run_records_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ood_eval.load_run_records(tmp_path / "missing.jsonl")


# ---------------------------------------------------------------- 指标


def test_compute_ood_metrics_known_rates():
    # 4 条构造：r1 端侧可执行对、r2 端侧可执行错、r3 上云边界正确上云(云对)、
    # r4 上云边界误发端侧(失败)。强基线全对，随机基线 = 期望正确率。
    records = [
        ood_eval.normalize_record(
            _record_row(record_id="r1", edge_executable=True, routed_outcome=True,
                        strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": True, "strong": True})
        ),
        ood_eval.normalize_record(
            _record_row(record_id="r2", edge_executable=True, routed_outcome=False,
                        strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": False, "strong": True})
        ),
        ood_eval.normalize_record(
            _record_row(record_id="r3", edge_executable=False, routed_to_cloud=True,
                        routed_outcome=None, strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": False, "strong": False})
        ),
        ood_eval.normalize_record(
            _record_row(record_id="r4", edge_executable=False, routed_to_cloud=False,
                        routed_outcome=True, strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": False, "strong": False})
        ),
    ]

    metrics = ood_eval.compute_ood_metrics(records)

    assert metrics.n_records == 4
    assert metrics.n_executable == 2
    assert metrics.n_cloud_boundary == 2
    assert metrics.n_comparable == 4
    # 路由有效正确 = [True, False, True, False] → 0.5。
    assert metrics.routed_rate == pytest.approx(0.5)
    assert metrics.strong_rate == pytest.approx(1.0)
    # 随机期望 = (2/3 + 1/3 + 0 + 0)/4 = 1/4。
    assert metrics.random_rate == pytest.approx(0.25)
    assert metrics.delta_vs_strong == pytest.approx(-0.5)
    assert metrics.delta_vs_random == pytest.approx(0.25)
    # 上云边界 2 条里只有 r3 正确上云 → 0.5。
    assert metrics.cloud_boundary_decision_rate == pytest.approx(0.5)
    assert not metrics.not_degraded
    # random_p = P(2/3 bern + 1/3 bern >= 2) = (2/3)*(1/3) = 2/9。
    assert metrics.random_p == pytest.approx(2 / 9)
    assert not metrics.better_than_random


def test_compute_ood_metrics_no_degradation_and_significant_vs_random():
    # 路由始终比随机好：路由全对(4/4=1.0)、强基线全对(1.0，不退化)；随机期望 0.5。
    records = []
    for i in range(16):
        records.append(
            ood_eval.normalize_record(
                _record_row(
                    record_id=f"r{i}", edge_executable=True, routed_outcome=True,
                    strong_outcome=True,
                    candidate_outcomes={"weak": i % 2 == 0, "medium": False, "strong": True},
                )
            )
        )
    metrics = ood_eval.compute_ood_metrics(records)
    assert metrics.routed_rate == pytest.approx(1.0)
    assert metrics.strong_rate == pytest.approx(1.0)
    assert metrics.not_degraded
    assert metrics.random_rate < metrics.routed_rate
    assert metrics.random_p < ood_eval.DEFAULT_ALPHA
    assert metrics.better_than_random


def test_compute_ood_metrics_excludes_incomplete_records():
    # 强基线未判 / 无任何随机候选 → 不进 comparable，正确率各按自身非 None 子集没有可比对象。
    records = [
        ood_eval.normalize_record(
            _record_row(record_id="r1", edge_executable=True, routed_outcome=True,
                        strong_outcome=None, candidate_outcomes={})
        ),
    ]
    metrics = ood_eval.compute_ood_metrics(records)
    assert metrics.n_comparable == 0
    assert metrics.routed_rate is None
    assert metrics.strong_rate is None
    assert metrics.random_rate is None


def test_compute_ood_metrics_requires_three_tiers_for_random_baseline():
    # code-review M6：三档不齐（任一档 null）的记录不参与随机基线（也不进 comparable），
    # 计数记入 n_incomplete_candidates；三档齐的记录照常参与。随机期望固定按三档均分，
    # 不再把未采档位剔出分母（否则单候选会退化成 0/1 确定性分布）。
    records = [
        ood_eval.normalize_record(
            _record_row(record_id="r1", edge_executable=True, routed_outcome=True,
                        strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": True, "strong": True})
        ),
        # 只采 strong 一档 → 三档不齐，剔除（旧口径会算成 1.0 确定性分布）。
        ood_eval.normalize_record(
            _record_row(record_id="r2", edge_executable=True, routed_outcome=True,
                        strong_outcome=True,
                        candidate_outcomes={"strong": True})
        ),
        # 只采 weak/medium 两档 → 三档不齐，剔除。
        ood_eval.normalize_record(
            _record_row(record_id="r3", edge_executable=True, routed_outcome=True,
                        strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": False})
        ),
    ]
    metrics = ood_eval.compute_ood_metrics(records)
    assert metrics.n_comparable == 1  # 只有 r1 三档齐
    assert metrics.n_incomplete_candidates == 2  # r2/r3 三档不齐被剔除
    assert metrics.random_rate == pytest.approx(2 / 3)  # 只算 r1，不含 r2/r3
    assert metrics.routed_rate == pytest.approx(1.0)
    assert metrics.strong_rate == pytest.approx(1.0)
    assert metrics.delta_vs_random == pytest.approx(1.0 - 2 / 3)
    # 只有一条三档齐记录，样本不足以确立显著性 → 保守不判「显著优于随机」。
    assert not metrics.better_than_random


def test_better_than_random_requires_minimum_sample():
    # 单条三档齐记录：三档全错 → 随机基线概率 0、路由对。若无样本下限，
    # random_p = P(S>=1) = 0 < α 会误判「显著优于随机」；收紧后应保守判 False。
    records = [
        ood_eval.normalize_record(
            _record_row(record_id="r0", edge_executable=True, routed_outcome=True,
                        strong_outcome=True,
                        candidate_outcomes={"weak": False, "medium": False, "strong": False})
        ),
    ]
    metrics = ood_eval.compute_ood_metrics(records)
    assert metrics.n_comparable == 1
    assert metrics.random_rate == pytest.approx(0.0)
    assert metrics.random_p == pytest.approx(0.0)
    assert metrics.delta_vs_random == pytest.approx(1.0)
    # 样本不足（< MIN_RANDOM_RECORDS）→ 不判显著。
    assert not metrics.better_than_random


# ---------------------------------------------------------------- 显著性检验


def test_mcnemar_paired_all_agree_gives_p_one():
    result = ood_eval.mcnemar_paired([True, True, False, False], [True, True, False, False])
    assert result.discordant_ab == 0 and result.discordant_ba == 0
    assert result.statistic == 0.0
    assert result.p_value == 1.0


def test_mcnemar_paired_one_each_direction():
    a = [True, True, False, False]
    b = [True, False, True, False]
    result = ood_eval.mcnemar_paired(a, b)
    # 配对差异：idx1 a对b错，idx2 a错b对 → 各 1。
    assert result.discordant_ab == 1
    assert result.discordant_ba == 1
    assert result.statistic == pytest.approx((abs(1 - 1) - 1.0) ** 2 / 2)
    # p = 1 - erf(sqrt(stat/2)) = 1 - erf(0.5) ≈ 0.4795。
    assert result.p_value == pytest.approx(0.4795001, abs=1e-6)


def test_mcnemar_paired_skips_none():
    result = ood_eval.mcnemar_paired([True, None, False], [None, True, False])
    assert result.discordant_ab == 0 and result.discordant_ba == 0
    assert result.statistic == 0.0 and result.p_value == 1.0


def test_chi2_cdf_1df():
    import math

    assert ood_eval._chi2_cdf_1df(0.0) == 0.0
    # 自由度 1 的 0.95 分位 ≈ 3.8414588。
    assert ood_eval._chi2_cdf_1df(3.8414588) == pytest.approx(0.95, abs=1e-3)
    # 与 erf(sqrt(x/2)) 定义一致。
    x = 2.0
    assert ood_eval._chi2_cdf_1df(x) == pytest.approx(math.erf(math.sqrt(x / 2)))


def test_poisson_binomial_prob_at_least():
    assert ood_eval.poisson_binomial_prob_at_least([], 0) == 1.0
    assert ood_eval.poisson_binomial_prob_at_least([], 1) == 0.0
    assert ood_eval.poisson_binomial_prob_at_least([0.5], 1) == pytest.approx(0.5)
    assert ood_eval.poisson_binomial_prob_at_least([0.5, 0.5], 2) == pytest.approx(0.25)
    assert ood_eval.poisson_binomial_prob_at_least([1.0, 1.0], 2) == pytest.approx(1.0)
    assert ood_eval.poisson_binomial_prob_at_least([1.0, 1.0], 3) == 0.0
    assert ood_eval.poisson_binomial_prob_at_least([0.0, 0.0], 1) == 0.0
    # 概率夹到 [0,1]：1.5→1.0、−0.5→0.0 → S ≡ 1，P(S≥1)=1。
    assert ood_eval.poisson_binomial_prob_at_least([1.5, -0.5], 1) == pytest.approx(1.0)


# ---------------------------------------------------------------- GSM8K（自选开源集）


def test_extract_number():
    assert ood_eval.extract_number("#### 16") == 16
    assert ood_eval.extract_number("1,234") == 1234
    assert ood_eval.extract_number("costs $5.50 total") == 5.5
    assert ood_eval.extract_number("-3 days") == -3
    assert ood_eval.extract_number("no digits here") is None
    assert ood_eval.extract_number("") is None


def test_extract_number_tightens_comma_grouping():
    # 「1,2,3」不是合法千分位分组，不再去逗号拼成 123（m7），取最后一个独立数字。
    assert ood_eval.extract_number("1,2,3") == 3
    assert ood_eval.extract_number("1,234,567") == 1234567  # 合法千分位仍兼容


def test_judge_gsm8k_answer():
    assert ood_eval.judge_gsm8k_answer("the answer is 16", "#### 16") is True
    assert ood_eval.judge_gsm8k_answer("so 1,234 in all", "#### 1234") is True
    assert ood_eval.judge_gsm8k_answer("result 15", "#### 16") is False
    assert ood_eval.judge_gsm8k_answer("no numeric", "#### 16") is None
    assert ood_eval.judge_gsm8k_answer("answer 16", "unknown") is None


def test_load_gsm8k_rows(tmp_path: Path):
    path = tmp_path / "gsm8k.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"question": f"q{i}", "answer": f"step by step... #### {i}"})
            for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    records = ood_eval.load_gsm8k_rows(path)
    assert [r["record_id"] for r in records] == ["gsm8k__1", "gsm8k__2", "gsm8k__3"]
    assert records[0]["benchmark"] == ood_eval.GSM8K_BENCHMARK
    assert records[0]["messages"] == [{"role": "user", "content": "q0"}]
    assert ood_eval.judge_gsm8k_answer("##### 0", records[0]["reference_answer"]) is True


def test_load_gsm8k_rows_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ood_eval.load_gsm8k_rows(tmp_path / "missing.jsonl")


def test_load_gsm8k_rows_blank_lines_keep_ids_contiguous(tmp_path: Path):
    # 空行跳过后 record_id 仍按「实际记录序数」连续（code-review s4，不依赖物理行号）。
    path = tmp_path / "gsm8k.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"question": "q1", "answer": "#### 1"}),
                "",
                json.dumps({"question": "q2", "answer": "#### 2"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    records = ood_eval.load_gsm8k_rows(path)
    assert [r["record_id"] for r in records] == ["gsm8k__1", "gsm8k__2"]


def test_extra_dataset_registry_includes_gsm8k():
    path = "placeholder"
    # 注册表已含 gsm8k；未注册的 benchmark 抛错。
    assert ood_eval.GSM8K_BENCHMARK in ood_eval._EXTRA_LOADERS
    with pytest.raises(ValueError, match="未注册"):
        ood_eval.load_extra_dataset("nope", path)


# ---------------------------------------------------------------- OOD 评测集组装


def _make_twinrouter(tmp_path: Path) -> Path:
    (tmp_path / "static").mkdir()
    counts = {"swebench": 2, "bfcl": 1, "pinchbench": 1, "mtrag": 1, "qmsum": 1}
    rows = []
    for benchmark, n in counts.items():
        for i in range(n):
            rows.append({
                "id": f"{benchmark}__{i}",
                "benchmark": benchmark,
                "messages": [{"role": "user", "content": f"{benchmark} {i}"}],
            })
    with (tmp_path / "static" / "question_bank.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return tmp_path


def test_load_execution_records_filters_out_training_workloads(tmp_path: Path):
    data_dir = _make_twinrouter(tmp_path)
    records = ood_eval.load_execution_records(data_dir=data_dir)
    assert len(records) == 4  # swebench 2 + bfcl 1 + pinchbench 1
    assert {r["benchmark"] for r in records} == set(EXECUTION_BENCHMARKS)
    assert all(r["benchmark"] not in ("mtrag", "qmsum") for r in records)


def test_execution_records_by_benchmark(tmp_path: Path):
    data_dir = _make_twinrouter(tmp_path)
    counts = ood_eval.execution_records_by_benchmark(data_dir=data_dir)
    assert counts == {"swebench": 2, "bfcl": 1, "pinchbench": 1}


def test_inspect_ood_set_reports_total(tmp_path: Path):
    info = ood_eval.inspect_ood_set(data_dir=_make_twinrouter(tmp_path))
    assert info["total_execution_prefixes"] == 4
    assert info["expected_execution_prefixes"] == ood_eval.EXPECTED_EXECUTION_PREFIX
    assert info["by_benchmark"]["swebench"] == 2


def test_constants():
    assert ood_eval.EXPECTED_EXECUTION_PREFIX == 632
    assert set(EXECUTION_BENCHMARKS) == {"swebench", "bfcl", "pinchbench"}
    assert ood_eval.TIERS == ("weak", "medium", "strong")