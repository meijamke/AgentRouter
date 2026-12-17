"""sample_subset.py 采样配额的短样本告警单测（m19）。"""

from __future__ import annotations

import sample_subset


def test_sample_warns_when_pool_short(monkeypatch, capsys):
    # 某 workload 记录不足：不再静默抽不满配额，而是 stderr 告警（m19）。
    monkeypatch.setattr(
        sample_subset,
        "load_question_bank",
        lambda: [{"benchmark": "mtrag", "id": f"r{i}"} for i in range(3)],
    )
    picked = sample_subset.sample({"mtrag": 5, "qmsum": 2}, seed=0)
    assert len(picked) == 3  # mtrag 只有 3 条、qmsum 0 条
    err = capsys.readouterr().err
    assert "记录不足" in err
    assert "mtrag 要 5 实采 3" in err
    assert "qmsum 要 2 实采 0" in err


def test_sample_silent_when_pools_sufficient(monkeypatch, capsys):
    monkeypatch.setattr(
        sample_subset,
        "load_question_bank",
        lambda: [{"benchmark": "mtrag", "id": f"r{i}"} for i in range(5)],
    )
    picked = sample_subset.sample({"mtrag": 3}, seed=0)
    assert len(picked) == 3
    assert capsys.readouterr().err == ""
