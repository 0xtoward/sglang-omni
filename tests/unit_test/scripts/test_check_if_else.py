# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_if_else.py and AGENTS.md diagnostic pointers."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_if_else, check_leading_underscore


def test_check_source_flags_bare_if_and_allows_complete_chains() -> None:
    source = (
        "def classify(value: int) -> int:\n"
        "    if value < 0:\n"
        "        return -1\n"
        "    if value == 0:\n"
        "        return 0\n"
        "    elif value == 1:\n"
        "        return 1\n"
        "    else:\n"
        "        return value\n"
    )
    violations = check_if_else.check_source(Path("sample.py"), source)
    assert [(v.lineno, v.col) for v in violations] == [(2, 4)]


def test_fix_file_inserts_else_pass_and_passes_recheck(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text(
        "def step(flag: bool) -> int:\n    if flag:\n        return 1\n    return 0\n",
        encoding="utf-8",
    )
    filled, leftover = check_if_else.fix_file(target)
    assert filled == 1
    assert leftover == []
    assert "else:\n        pass\n" in target.read_text(encoding="utf-8")


def test_existing_style_linters_direct_fixes_to_agents_md(
    capsys: pytest.CaptureFixture[str],
) -> None:
    if_violation = check_if_else.Violation(Path("sglang_omni/demo.py"), 3, 4, 4)
    assert check_if_else.report_violations([if_violation]) == 1
    if_err = capsys.readouterr().err
    assert "Read AGENTS.md before fixing." in if_err

    underscore_violation = check_leading_underscore.Violation(
        Path("sglang_omni/demo.py"), 5, 0, "_helper", "function"
    )
    assert check_leading_underscore.report_violations([underscore_violation]) == 1
    underscore_err = capsys.readouterr().err
    assert "Read AGENTS.md before fixing." in underscore_err
