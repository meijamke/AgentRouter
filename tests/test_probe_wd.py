"""probe_wd.py w_d 扫描的单测（合成数据，纯 CPU，无网络无密钥）。"""

from __future__ import annotations

import math

import pytest

import probe_wd
from answer_table import AnswerEntry
from routing_eval import WEAK_ID, MEDIUM_ID, STRONG_ID

WEAK = WEAK_ID
MEDIUM = MEDIUM_ID
STRONG = STRONG_ID


def _entry(correct, it=100, ot=50) -> AnswerEntry:
    return AnswerEntry(correct=correct, input_tokens=it, output_tokens=ot)


def _record(pid: str) -> dict:
    return {
        "id": pid,
        "benchmark": "qmsum",
        "messages": [{"role": "user", "content": f"prefix {pid}"}],
        "step_index": 1,
        "total_steps": 1,
    }


def _answer_table(n: int = 12) -> dict:
    table: dict = {}
    for i in range(n):
        pid = f"p{i}"
        # strong 全对、medium 全对、weak 一半对 → 有明确的质量分化。
        table[pid] = {
            WEAK: _entry(i % 2 == 0),
            MEDIUM: _entry(True),
            STRONG: _entry(True),
        }
    return table


def _records(n: int = 12) -> dict:
    return {f"p{i}": _record(f"p{i}") for i in range(n)}


def test_scan_wd_returns_one_row_per_wd():
    table = _answer_table()
    records = _records()
    rows = probe_wd.scan_wd(
        table, records, w_d_grid=[0.0, 1.0], seeds=[0], train_frac=0.5, epochs=10
    )
    assert [r.w_d for r in rows] == [0.0, 1.0]
    for r in rows:
        assert 0.0 <= r.correct_rate_mean <= 1.0
        assert 0.0 <= r.ndcg_mean <= 1.0 + 1e-9
        assert r.latency_mean >= 0
        assert r.n_test_prefixes > 0


def test_scan_wd_lower_wd_does_not_reduce_correct_rate_vs_speed_preference():
    # 仅冒烟：w_d=0（纯质量）在「strong/medium 全对、weak 一半对」上，路由正确率应达到 1.0。
    table = _answer_table()
    records = _records()
    rows = probe_wd.scan_wd(
        table, records, w_d_grid=[0.0], seeds=[0], train_frac=0.5, epochs=30
    )
    assert abs(rows[0].correct_rate_mean - 1.0) < 1e-6


def test_tier_baselines_keys_and_ranges():
    table = _answer_table()
    held = probe_wd.tier_baselines(table, seeds=[0], train_frac=0.5)
    assert set(held) == {"weak", "medium", "strong"}
    cr, lat, n = held["strong"]
    assert abs(cr - 1.0) < 1e-9  # strong 全对
    assert lat >= 0
    assert n > 0


def test_full_set_tier_baselines_counts_all_prefixes():
    table = _answer_table(n=12)
    full = probe_wd.full_set_tier_baselines(table)
    assert full["medium"][2] == 12  # medium 全有判定
    assert abs(full["medium"][0] - 1.0) < 1e-9
    assert abs(full["weak"][0] - 0.5) < 1e-9  # weak 一半对


def test_mean_std():
    mean, std = probe_wd._mean_std([2.0, 4.0])
    assert mean == 3.0
    assert abs(std - math.sqrt(2.0)) < 1e-9  # 样本标准差 ÷(n−1)，非总体 ÷n（m4）
    assert math.isnan(probe_wd._mean_std([])[0])
    assert probe_wd._mean_std([5.0]) == (5.0, 0.0)  # 单样本无离散度


def test_scan_wd_empty_seeds_raises():
    with pytest.raises(ValueError, match="seeds 不能为空"):
        probe_wd.scan_wd(_answer_table(), _records(), w_d_grid=[0.0], seeds=[])


# ---------------------------------------------------------------- 空输入边界（T12）

def test_main_empty_seeds_returns_error(capsys):
    # --seeds 解析为空 → 提示并返回非零（不进入 seeds[0] IndexError）。
    assert probe_wd.main(["--seeds", ""]) == 1
    assert "种子" in capsys.readouterr().err


def test_main_empty_w_ds_returns_error(capsys):
    assert probe_wd.main(["--w-ds", ""]) == 1
    assert "w_d" in capsys.readouterr().err
