#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lint backticks in Python comments and standalone string literals.

Every first-party Python file in the repository is in scope, excluding vendor
copies under sglang_omni/vendor/ and Voxt/third_party/. Backticks are Markdown
or reStructuredText markup and are not allowed in Python comments, docstrings,
or standalone string expression statements. There is no noqa exemption.
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_ROOTS = (
    REPO_ROOT / "sglang_omni" / "vendor",
    REPO_ROOT / "Voxt" / "third_party",
)
SKIPPED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)
BACKTICK = "`"
LINE_BREAK_PATTERN = re.compile(r"\r\n|\n|\r")
AGENTS_GUIDE = "AGENTS.md"
STYLE_GUIDE = ".claude/skills/code-review/coding-style.md"


@dataclass(frozen=True, kw_only=True)
class Violation:
    path: Path
    line_number: int
    column: int
    kind: str


@dataclass(frozen=True, kw_only=True)
class TextSpan:
    start_line: int
    start_column: int
    end_line: int
    end_column: int

    def contains(self, start: tuple[int, int], end: tuple[int, int]) -> bool:
        return (self.start_line, self.start_column) <= start and end <= (
            self.end_line,
            self.end_column,
        )


def repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()
    else:
        pass


def is_in_scope(path: Path) -> bool:
    resolved = path.resolve()
    if resolved.suffix != ".py":
        return False
    elif any(resolved.is_relative_to(excluded) for excluded in EXCLUDED_ROOTS):
        return False
    elif resolved.is_relative_to(REPO_ROOT):
        relative_parts = resolved.relative_to(REPO_ROOT).parts[:-1]
        return not any(part in SKIPPED_DIR_NAMES for part in relative_parts)
    else:
        return True


def iter_default_files() -> list[Path]:
    discovered: list[Path] = []
    for root_text, dir_names, file_names in os.walk(REPO_ROOT):
        root_path = Path(root_text)
        kept_dirs: list[str] = []
        for dir_name in sorted(dir_names):
            candidate = (root_path / dir_name).resolve()
            if dir_name in SKIPPED_DIR_NAMES:
                pass
            elif any(candidate.is_relative_to(excluded) for excluded in EXCLUDED_ROOTS):
                pass
            else:
                kept_dirs.append(dir_name)
        dir_names[:] = kept_dirs
        for file_name in sorted(file_names):
            if file_name.endswith(".py"):
                file_path = root_path / file_name
                if is_in_scope(file_path):
                    discovered.append(file_path)
                else:
                    pass
            else:
                pass
    return sorted(discovered)


def resolve_targets(raw_paths: list[str]) -> list[Path]:
    if not raw_paths:
        return iter_default_files()
    else:
        resolved: list[Path] = []
        for item in raw_paths:
            candidate = Path(item)
            if is_in_scope(candidate):
                resolved.append(candidate)
            else:
                pass
        return resolved


def byte_offset_to_char_offset(
    source_lines: list[str], line_number: int, byte_offset: int
) -> int:
    # note (0xtoward): ast reports UTF-8 byte offsets while tokenize reports character offsets.
    line_bytes = source_lines[line_number - 1].encode("utf-8")
    return len(line_bytes[:byte_offset].decode("utf-8"))


def standalone_string_spans(tree: ast.AST, source_lines: list[str]) -> list[TextSpan]:
    spans: list[TextSpan] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            value_node = node.value
            end_line = value_node.end_lineno or value_node.lineno
            end_byte = value_node.end_col_offset
            if end_byte is None:
                end_column = len(source_lines[end_line - 1])
            else:
                end_column = byte_offset_to_char_offset(
                    source_lines, end_line, end_byte
                )
            start_column = byte_offset_to_char_offset(
                source_lines, value_node.lineno, value_node.col_offset
            )
            spans.append(
                TextSpan(
                    start_line=value_node.lineno,
                    start_column=start_column,
                    end_line=end_line,
                    end_column=end_column,
                )
            )
        else:
            pass
    return spans


def token_backtick_positions(token: tokenize.TokenInfo) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    start_line, start_column = token.start
    for offset, segment in enumerate(LINE_BREAK_PATTERN.split(token.string)):
        backtick_index = segment.find(BACKTICK)
        if backtick_index >= 0:
            column = start_column + backtick_index if offset == 0 else backtick_index
            positions.append((start_line + offset, column))
        else:
            pass
    return positions


def check_source(path: Path, source: str) -> list[Violation]:
    if BACKTICK not in source:
        return []
    else:
        pass
    tree = ast.parse(source, filename=str(path))
    source_lines = io.StringIO(source, newline="").readlines()
    string_spans = standalone_string_spans(tree, source_lines)
    violations: list[Violation] = []
    seen_lines: set[tuple[int, str]] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and BACKTICK in token.string:
            kind = "comment"
        elif (
            token.type == tokenize.STRING
            and BACKTICK in token.string
            and any(span.contains(token.start, token.end) for span in string_spans)
        ):
            kind = "docstring"
        else:
            continue
        for line_number, column in token_backtick_positions(token):
            key = (line_number, kind)
            if key not in seen_lines:
                seen_lines.add(key)
                violations.append(
                    Violation(
                        path=path,
                        line_number=line_number,
                        column=column,
                        kind=kind,
                    )
                )
            else:
                pass
    return sorted(
        violations,
        key=lambda item: (item.line_number, item.column, item.kind),
    )


def check_file(path: Path) -> list[Violation]:
    with tokenize.open(path) as source_file:
        source = source_file.read()
    return check_source(path, source)


def format_violation(violation: Violation) -> str:
    relative = repo_relative(violation.path)
    if violation.kind == "comment":
        subject = "Python comments"
    else:
        subject = "Python docstrings or standalone string literals"
    return (
        f"{relative}:{violation.line_number}:{violation.column}: "
        f"Backticks are not allowed in {subject}. "
        f"Use plain text. Read {AGENTS_GUIDE} before fixing."
    )


def report_violations(violations: list[Violation]) -> int:
    if not violations:
        return 0
    else:
        pass
    for violation in violations:
        print(format_violation(violation), file=sys.stderr)
    print(
        f"{len(violations)} line(s) with backticks in Python comments or docstrings. "
        f"Read {AGENTS_GUIDE} and {STYLE_GUIDE} before fixing.",
        file=sys.stderr,
    )
    return 1


def run_check(paths: list[Path]) -> int:
    violations: list[Violation] = []
    for path in paths:
        try:
            violations.extend(check_file(path))
        except (OSError, SyntaxError, UnicodeError, tokenize.TokenError) as exc:
            print(f"{repo_relative(path)}: failed to parse: {exc}", file=sys.stderr)
            return 2
        else:
            pass
    return report_violations(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Python files to check (defaults to all first-party .py files)",
    )
    args = parser.parse_args(argv)
    targets = resolve_targets(args.paths)
    return run_check(targets)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
