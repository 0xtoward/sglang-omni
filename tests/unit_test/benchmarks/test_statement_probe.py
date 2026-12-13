# SPDX-License-Identifier: Apache-2.0
"""Tests for the zero-diff AST statement timing probe."""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import types
from pathlib import Path

import pytest

import benchmarks.metrics.statement_probe as probe_module
from benchmarks.metrics.statement_probe import (
    StatementRecorder,
    format_statement_table,
    mark_statement,
    parse_target_spec,
    rewrite_module_source,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SLOW_THRESHOLD_MS = 2.0
FAST_VALUE = 7


def test_statement_probe_rewrites_functions_and_methods_and_splits_return_call_arguments() -> (
    None
):
    source = (
        '"""Sample docstring."""\n'
        "from __future__ import annotations\n\n"
        "def combine(alpha: int, *, beta: int) -> int:\n"
        "    return alpha + beta\n\n"
        "class Worker:\n"
        "    def step(self, value: int) -> int:\n"
        '        """Method docstring."""\n'
        "        doubled = value * 2\n"
        "        return combine(doubled + 1, beta=value + 3)\n\n"
        "def raise_on_negative(value: int) -> int:\n"
        "    if value < 0:\n"
        '        raise ValueError("negative")\n'
        "    else:\n"
        "        return value\n"
    )
    recorder = StatementRecorder(slow_threshold_ms=0.1)
    previous_recorder = probe_module.ACTIVE_RECORDER
    probe_module.ACTIVE_RECORDER = recorder
    target_module = types.ModuleType("sample_target")

    try:
        rewritten, matched = rewrite_module_source(
            source,
            filename="sample_target.py",
            target_qualnames={"Worker.step", "raise_on_negative"},
            recurse_branches=False,
        )
        exec(compile(rewritten, "sample_target.py", "exec"), target_module.__dict__)
        worker = target_module.Worker()
        result = worker.step(4)
        raised_line = 0
        try:
            target_module.raise_on_negative(-1)
        except ValueError as exc:
            assert str(exc) == "negative"
            traceback_node = exc.__traceback__
            while traceback_node is not None:
                if traceback_node.tb_frame.f_code.co_filename == "sample_target.py":
                    raised_line = traceback_node.tb_lineno
                else:
                    pass
                traceback_node = traceback_node.tb_next
    finally:
        probe_module.ACTIVE_RECORDER = previous_recorder

    snapshot = recorder.snapshot_buckets()
    assert matched == 2
    assert result == 16
    assert raised_line == 15
    assert "Worker.step L10 = doubled" in snapshot
    assert "Worker.step L11 return arg 0" in snapshot
    assert "Worker.step L11 return beta=" in snapshot
    assert "Worker.step L11 return value" in snapshot
    assert all(not key.startswith("combine ") for key in snapshot)


def test_statement_probe_recurse_branches_times_if_with_try_without_instrumenting_loops() -> (
    None
):
    source = (
        "import contextlib\n\n"
        "@contextlib.contextmanager\n"
        "def open_box():\n"
        "    yield 1\n\n"
        "def run_branches(flag: bool) -> int:\n"
        "    total = 0\n"
        "    if flag:\n"
        "        with open_box():\n"
        "            try:\n"
        "                total += 10\n"
        "            finally:\n"
        "                total += 1\n"
        "    else:\n"
        "        total += 2\n"
        "    for index in range(500):\n"
        "        total += index\n"
        "    return total\n"
    )
    recorder = StatementRecorder(slow_threshold_ms=0.1)
    previous_recorder = probe_module.ACTIVE_RECORDER
    probe_module.ACTIVE_RECORDER = recorder
    branch_module = types.ModuleType("branch_target")

    try:
        rewritten, matched = rewrite_module_source(
            source,
            filename="branch_target.py",
            target_qualnames={"run_branches"},
            recurse_branches=True,
        )
        exec(compile(rewritten, "branch_target.py", "exec"), branch_module.__dict__)
        actual = branch_module.run_branches(True)
    finally:
        probe_module.ACTIVE_RECORDER = previous_recorder

    snapshot = recorder.snapshot_buckets()
    assert matched == 1
    assert actual == 11 + sum(range(500))
    assert any(key.startswith("run_branches L10 with open_box()") for key in snapshot)
    assert snapshot["run_branches L12 = total"]["count"] == 1
    assert snapshot["run_branches L14 = total"]["count"] == 1
    assert snapshot["run_branches L17 For"]["count"] == 1


def test_statement_probe_cli_instruments_subprocesses_without_modifying_source_files(
    tmp_path: Path,
) -> None:
    package_dir = tmp_path / "probe_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("")
    target_file = package_dir / "work_mod.py"
    target_source = (
        "from __future__ import annotations\n"
        "import time\n\n"
        "class StageRunner:\n"
        "    def fast_part(self) -> int:\n"
        f"        return {FAST_VALUE}\n\n"
        "    def run(self, pause_seconds: float) -> int:\n"
        "        value = self.fast_part()\n"
        "        time.sleep(pause_seconds)\n"
        "        return value + 1\n"
    )
    target_file.write_text(target_source)
    py_compile.compile(str(target_file), doraise=True)
    before_bytes = target_file.read_bytes()
    before_mtime_ns = target_file.stat().st_mtime_ns
    driver = tmp_path / "run_driver.py"
    driver.write_text(
        "import subprocess\n"
        "import sys\n"
        "from probe_pkg.work_mod import StageRunner\n\n"
        'if "--child" in sys.argv:\n'
        "    runner = StageRunner()\n"
        "    assert runner.run(0.015) == 8\n"
        "else:\n"
        "    runner = StageRunner()\n"
        "    assert runner.run(0.0) == 8\n"
        '    child = subprocess.run([sys.executable, __file__, "--child"], check=True)\n'
        "    assert child.returncode == 0\n"
        "    sys.exit(3)\n"
    )
    out_dir = tmp_path / "probe_out"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{REPO_ROOT}"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.metrics.statement_probe",
            "--target",
            "probe_pkg.work_mod:StageRunner.run",
            "--output-dir",
            str(out_dir),
            "--slow-ms",
            str(SLOW_THRESHOLD_MS),
            "--",
            sys.executable,
            str(driver),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 3
    assert target_file.read_bytes() == before_bytes
    assert target_file.stat().st_mtime_ns == before_mtime_ns
    probe_files = sorted(out_dir.glob("probe_*.json"))
    assert len(probe_files) == 2
    summary = json.loads((out_dir / "summary.json").read_text())
    by_key = {row["key"]: row for row in summary["statements"]}
    sleep_row = by_key["StageRunner.run L10 time.sleep(pause_seconds)"]
    assert sleep_row["count"] == 2
    assert sleep_row["slow_count"] == 1
    assert sleep_row["wall_mean_ms"] > sleep_row["cpu_mean_ms"]
    assert by_key["StageRunner.run L9 = value"]["count"] == 2
    report_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.metrics.statement_probe",
            "--report",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "StageRunner.run L10 time.sleep(pause_seconds)" in report_run.stdout
    assert "cpu mean ms" in report_run.stdout


@pytest.mark.parametrize(
    ("raw_spec", "error_pattern"),
    [
        ("no_colon", "Expected MODULE:QUALNAME"),
        (":func", "Invalid module name"),
        ("pkg.mod:", "Invalid symbol qualname"),
        ("pkg.bad-name:func", "Invalid module name"),
        ("pkg.mod:bad-attr", "Invalid symbol qualname"),
    ],
)
def test_statement_probe_rejects_invalid_target_specs(
    raw_spec: str, error_pattern: str
) -> None:
    with pytest.raises(ValueError, match=error_pattern):
        parse_target_spec(raw_spec)


def test_statement_probe_format_table_and_mark_statement_preserve_signature() -> None:
    table = format_statement_table([], slow_threshold_ms=0.5)
    wall, cpu = mark_statement("noop", 1.0, 1.0)

    assert "(none)" in table
    assert wall > 0.0 and cpu >= 0.0
