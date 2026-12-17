"""probe_lambda_contrast.py 空 answer_table 前置守卫单测（m22）。"""

from __future__ import annotations

import probe_lambda_contrast
import train


def test_main_empty_answer_table_short_circuits(monkeypatch, capsys):
    # answer_table 为空时提前返回并给出可诊断提示，不再跑到除零/z越界（m22）。
    monkeypatch.setattr(train, "load_answer_table", lambda: {})
    probe_lambda_contrast.main()
    assert "answer_table 为空" in capsys.readouterr().out