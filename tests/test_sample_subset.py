"""sample_subset.py 分层抽样的单测（monkeypatch 题库加载，无网络无真实数据）。"""

from __future__ import annotations

import sample_subset


def _bank():
    """可控题库：mtrag 3 条、qmsum 2 条、bfcl 1 条。"""
    recs = []
    for i in range(3):
        recs.append({"id": f"mtrag{i}", "benchmark": "mtrag"})
    for i in range(2):
        recs.append({"id": f"qmsum{i}", "benchmark": "qmsum"})
    recs.append({"id": "bfcl0", "benchmark": "bfcl"})
    return recs


def _patch(monkeypatch):
    monkeypatch.setattr(sample_subset, "load_question_bank", _bank)


def test_sample_zero_count_returns_empty(monkeypatch):
    _patch(monkeypatch)
    assert sample_subset.sample({"mtrag": 0}, seed=42) == []


def test_sample_stratified_picks_per_workload(monkeypatch):
    _patch(monkeypatch)
    picked = sample_subset.sample({"mtrag": 2, "qmsum": 2, "bfcl": 1}, seed=42)
    benchmarks = sorted(r["benchmark"] for r in picked)
    assert benchmarks == ["bfcl", "mtrag", "mtrag", "qmsum", "qmsum"]


def test_sample_caps_insufficient_pool(monkeypatch):
    # 请求 5 条 mtrag 但库里只有 3 条 → 静默少采（取 min(n, len(pool))）。
    _patch(monkeypatch)
    picked = sample_subset.sample({"mtrag": 5}, seed=0)
    assert len(picked) == 3
    assert all(r["benchmark"] == "mtrag" for r in picked)


def test_sample_seed_reproducible(monkeypatch):
    _patch(monkeypatch)
    a = sample_subset.sample({"mtrag": 2, "qmsum": 2}, seed=7)
    b = sample_subset.sample({"mtrag": 2, "qmsum": 2}, seed=7)
    assert [r["id"] for r in a] == [r["id"] for r in b]
