# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/check_no_backticks.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_no_backticks

BT = chr(96)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            f"# Use {BT}foo{BT} here.\nvalue = 1\n",
            [(1, 6, "comment")],
            id="single-backtick-comment",
        ),
        pytest.param(
            f"value = 1  # Avoid {BT}{BT}bar{BT}{BT} and {BT}baz{BT}\n",
            [(1, 19, "comment")],
            id="inline-comment-reported-once-per-line",
        ),
        pytest.param(
            f'"""Module {BT}{BT}doc{BT}{BT}."""\n',
            [(1, 10, "docstring")],
            id="module-docstring-double-backticks",
        ),
        pytest.param(
            (
                "class Example:\n"
                f'    """See :class:{BT}Foo{BT}."""\n'
                "    field: int\n"
                f'    """Field {BT}flag{BT}."""\n'
                "    async def run(self) -> None:\n"
                f'        r"""Line 1\n        Line 2 {BT}{BT}{BT}python\n        """\n'
                "        def inner() -> None:\n"
                f"            'Nested {BT}doc{BT}'\n"
                "            return None\n"
                "        return None\n"
            ),
            [
                (2, 18, "docstring"),
                (4, 13, "docstring"),
                (7, 15, "docstring"),
                (10, 20, "docstring"),
            ],
            id="class-attribute-async-nested-docstrings",
        ),
        pytest.param(
            (
                "def greet() -> None:\n"
                "    (\n"
                f'        "part one {BT}a{BT} "\n'
                f'        "part two {BT}b{BT}"\n'
                "    )\n"
                "    return None\n"
            ),
            [(3, 18, "docstring"), (4, 18, "docstring")],
            id="parenthesized-concatenated-docstring",
        ),
        pytest.param(
            f'x = "你好"; """Doc {BT}foo{BT}"""  # 注释 {BT}bar{BT}\n',
            [(1, 17, "docstring"), (1, 32, "comment")],
            id="utf8-byte-to-char-offset-alignment",
        ),
        pytest.param(
            f"value = 1  # Use {BT}foo{BT}  # noqa: no-backticks\n",
            [(1, 17, "comment")],
            id="no-noqa-exemption",
        ),
    ],
)
def test_check_source_flags_backticks_in_comments_and_docstrings(
    source: str, expected: list[tuple[int, int, str]]
) -> None:
    violations = check_no_backticks.check_source(Path("sample.py"), source)
    actual = [(v.line_number, v.column, v.kind) for v in violations]
    assert actual == expected


def test_check_source_ignores_runtime_strings_fstrings_bytes_and_escapes() -> None:
    source = (
        '"""Plain text docstring without markup."""\n'
        "# Plain comment without markup.\n"
        f'PROMPT = "Use {BT}{BT}{BT}python\\nprint(1)\\n{BT}{BT}{BT}"\n'
        f'SQL = "SELECT {BT}id{BT} FROM items"\n'
        f'RAW_BYTES = b"{BT}bytes{BT}"\n'
        'ESCAPED_DOC = "\\x60not literal\\x60"\n'
        '"""Escaped \\x60 in docstring stays allowed."""\n'
        "def render(name: str) -> str:\n"
        f'    return f"hello {BT}{{name}}{BT}"\n'
    )
    assert check_no_backticks.check_source(Path("clean.py"), source) == []


def test_is_in_scope_excludes_vendor_and_third_party() -> None:
    repo = check_no_backticks.REPO_ROOT
    assert check_no_backticks.is_in_scope(repo / "sglang_omni" / "cli" / "config.py")
    assert check_no_backticks.is_in_scope(repo / "tests" / "unit_test" / "sample.py")
    assert not check_no_backticks.is_in_scope(
        repo / "sglang_omni" / "vendor" / "sglang" / "environ.py"
    )
    assert not check_no_backticks.is_in_scope(
        repo / "Voxt" / "third_party" / "pkg" / "mod.py"
    )
    assert not check_no_backticks.is_in_scope(repo / "README.md")


def test_cli_reports_agents_md_and_handles_clean_violation_and_syntax_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_file = tmp_path / "clean.py"
    clean_file.write_text('"""Clean module."""\nvalue = 1\n', encoding="utf-8")
    assert check_no_backticks.main([str(clean_file)]) == 0

    bad_file = tmp_path / "bad.py"
    bad_file.write_text(
        f'"""Uses {BT}code{BT}."""\n# Also {BT}x{BT}\n',
        encoding="utf-8",
    )
    assert check_no_backticks.main([str(bad_file)]) == 1
    captured = capsys.readouterr()
    assert "Read AGENTS.md before fixing." in captured.err
    assert ".claude/skills/code-review/coding-style.md" in captured.err
    assert "bad.py:1:8:" in captured.err
    assert "bad.py:2:7:" in captured.err

    latin1_file = tmp_path / "latin1.py"
    latin1_file.write_bytes(
        f"# -*- coding: latin-1 -*-\n# caf\xe9 {BT}x{BT}\n".encode("latin-1")
    )
    assert check_no_backticks.main([str(latin1_file)]) == 1
    assert "latin1.py:2:7:" in capsys.readouterr().err

    broken_file = tmp_path / "broken.py"
    broken_file.write_text(f"def broken(:\n    # {BT}x{BT}\n", encoding="utf-8")
    assert check_no_backticks.main([str(broken_file)]) == 2
    assert "failed to parse" in capsys.readouterr().err
