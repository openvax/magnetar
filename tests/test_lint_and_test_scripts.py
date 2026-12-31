"""Tests for ./lint.sh and ./test.sh error handling and argument forwarding (#328)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import venv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LINT_SH = REPO_ROOT / "lint.sh"
TEST_SH = REPO_ROOT / "test.sh"


def _make_stub_executable(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_empty_venv(venv_dir: Path) -> Path:
    venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
    return venv_dir / "bin" / "python"


def test_lint_sh_fails_with_hint_when_ruff_is_missing(tmp_path: Path) -> None:
    py = _create_empty_venv(tmp_path / "empty_venv")
    env = {"PATH": "/usr/bin:/bin", "PYTHON": str(py)}
    proc = subprocess.run([str(LINT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "Passes ruff check" not in proc.stdout
    assert "Passes ty check" not in proc.stdout
    assert "ruff" in proc.stderr.lower()
    assert "pip install" in proc.stderr


def test_lint_sh_fails_with_hint_when_ty_is_missing(tmp_path: Path) -> None:
    py = _create_empty_venv(tmp_path / "ruff_only_venv")
    _make_stub_executable(py.parent / "ruff", "exit 0")
    env = {"PATH": "/usr/bin:/bin", "PYTHON": str(py)}
    proc = subprocess.run([str(LINT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "Passes ruff check" in proc.stdout
    assert "Passes ty check" not in proc.stdout
    assert "ty" in proc.stderr.lower()
    assert "pip install" in proc.stderr


def test_lint_sh_propagates_nonzero_tool_exit(tmp_path: Path) -> None:
    py = _create_empty_venv(tmp_path / "failing_venv")
    _make_stub_executable(py.parent / "ruff", 'echo "lint failure" >&2; exit 7')
    _make_stub_executable(py.parent / "ty", "exit 0")
    env = {"PATH": "/usr/bin:/bin", "PYTHON": str(py)}
    proc = subprocess.run([str(LINT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 7
    assert "Passes ruff check" not in proc.stdout
    assert "Passes ty check" not in proc.stdout

    # Now ruff passes and ty fails with exit 9
    _make_stub_executable(py.parent / "ruff", "exit 0")
    _make_stub_executable(py.parent / "ty", 'echo "type failure" >&2; exit 9')
    proc2 = subprocess.run([str(LINT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 9
    assert "Passes ruff check" in proc2.stdout
    assert "Passes ty check" not in proc2.stdout


def test_lint_sh_normal_run_passes_and_checks_ci_wiring() -> None:
    env = {**os.environ, "PYTHON": sys.executable}
    proc = subprocess.run([str(LINT_SH)], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "Passes ruff check" in proc.stdout
    assert "Passes ty check" in proc.stdout
    ci_yml = (REPO_ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8")
    assert "./lint.sh" in ci_yml


def test_test_sh_forwards_pytest_selection_arguments() -> None:
    env = {**os.environ, "PYTHON": sys.executable}
    proc = subprocess.run(
        [str(TEST_SH), "--collect-only", "-k", "test_lint_sh_propagates_nonzero_tool_exit"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    collected = [ln.strip() for ln in proc.stdout.splitlines() if "::test_" in ln]
    assert collected == ["tests/test_lint_and_test_scripts.py::test_lint_sh_propagates_nonzero_tool_exit"]
