# SPDX-License-Identifier: Apache-2.0
"""In-memory AST statement-level timing probe for multi-process Python code.

Instruments target functions and methods at import time without modifying files
on disk or reading stale bytecode caches, records wall and thread CPU durations
per statement across child processes, and merges results into a table.
"""

from __future__ import annotations

import argparse
import ast
import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SLOW_MS = 0.1
RESERVOIR_LIMIT = 2048
MAX_DESCRIPTION_CHARS = 48
CONFIG_ENV_VAR = "STATEMENT_PROBE_CONFIG"
PROBE_FILE_PREFIX = "probe_"
PROBE_FILE_SUFFIX = ".json"
SUMMARY_FILE_NAME = "summary.json"
CONFIG_FILE_NAME = "config.json"

ScalarJson = int | float | str | bool | None
BucketJson = dict[str, int | float | list[float]]


@dataclass(kw_only=True, frozen=True)
class TargetSpec:
    """Importable module path and dotted function or method name to probe."""

    module_name: str
    qualname: str


@dataclass(kw_only=True)
class StatementBucket:
    """Running wall and thread CPU counters plus bounded reservoir samples."""

    count: int = 0
    wall_sum_ms: float = 0.0
    wall_max_ms: float = 0.0
    cpu_sum_ms: float = 0.0
    cpu_max_ms: float = 0.0
    slow_count: int = 0
    slow_wall_sum_ms: float = 0.0
    slow_wall_max_ms: float = 0.0
    wall_samples_ms: list[float] = field(default_factory=list)


@dataclass(kw_only=True, frozen=True)
class StatementSummary:
    """Merged per-statement summary across all processes."""

    key: str
    count: int
    wall_total_ms: float
    wall_mean_ms: float
    wall_p50_ms: float
    wall_p90_ms: float
    wall_max_ms: float
    cpu_mean_ms: float
    slow_count: int
    slow_wall_mean_ms: float


def parse_target_spec(raw: str) -> TargetSpec:
    """Parse a module:qualname specification into a TargetSpec."""
    if ":" not in raw:
        raise ValueError(f"Expected MODULE:QUALNAME target spec, got {raw!r}")
    else:
        pass
    module_name, qualname = raw.split(":", 1)
    module_parts = module_name.split(".")
    qual_parts = qualname.split(".")
    if not module_name or any(not part.isidentifier() for part in module_parts):
        raise ValueError(f"Invalid module name in target spec {raw!r}")
    else:
        pass
    if not qualname or any(not part.isidentifier() for part in qual_parts):
        raise ValueError(f"Invalid symbol qualname in target spec {raw!r}")
    else:
        pass
    return TargetSpec(module_name=module_name, qualname=qualname)


def compute_percentile(sorted_values: list[float], fraction: float) -> float:
    """Return a deterministic linear-interpolated quantile from sorted values."""
    if not sorted_values:
        return 0.0
    elif len(sorted_values) == 1:
        return sorted_values[0]
    else:
        position = fraction * (len(sorted_values) - 1)
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(sorted_values) - 1)
        weight = position - lower_index
        return (
            sorted_values[lower_index] * (1.0 - weight)
            + sorted_values[upper_index] * weight
        )


class StatementRecorder:
    """Thread-safe and fork-safe per-process statement duration recorder."""

    def __init__(self, *, slow_threshold_ms: float) -> None:
        self.slow_threshold_ms = slow_threshold_ms
        self.lock = threading.Lock()
        self.sampler = random.Random(0)
        self.buckets: dict[str, StatementBucket] = {}

    def record(self, key: str, wall_ms: float, cpu_ms: float) -> None:
        with self.lock:
            bucket = self.buckets.get(key)
            if bucket is None:
                bucket = StatementBucket()
                self.buckets[key] = bucket
            else:
                pass
            bucket.count += 1
            bucket.wall_sum_ms += wall_ms
            if wall_ms > bucket.wall_max_ms:
                bucket.wall_max_ms = wall_ms
            else:
                pass
            bucket.cpu_sum_ms += cpu_ms
            if cpu_ms > bucket.cpu_max_ms:
                bucket.cpu_max_ms = cpu_ms
            else:
                pass
            if wall_ms >= self.slow_threshold_ms:
                bucket.slow_count += 1
                bucket.slow_wall_sum_ms += wall_ms
                if wall_ms > bucket.slow_wall_max_ms:
                    bucket.slow_wall_max_ms = wall_ms
                else:
                    pass
            else:
                pass
            if len(bucket.wall_samples_ms) < RESERVOIR_LIMIT:
                bucket.wall_samples_ms.append(wall_ms)
            else:
                slot = self.sampler.randrange(bucket.count)
                if slot < RESERVOIR_LIMIT:
                    bucket.wall_samples_ms[slot] = wall_ms
                else:
                    pass

    def reset_after_fork(self) -> None:
        self.lock = threading.Lock()
        self.sampler = random.Random(0)
        self.buckets = {}

    def snapshot_buckets(self) -> dict[str, BucketJson]:
        with self.lock:
            return {
                key: {
                    "count": bucket.count,
                    "wall_sum_ms": bucket.wall_sum_ms,
                    "wall_max_ms": bucket.wall_max_ms,
                    "cpu_sum_ms": bucket.cpu_sum_ms,
                    "cpu_max_ms": bucket.cpu_max_ms,
                    "slow_count": bucket.slow_count,
                    "slow_wall_sum_ms": bucket.slow_wall_sum_ms,
                    "slow_wall_max_ms": bucket.slow_wall_max_ms,
                    "wall_samples_ms": list(bucket.wall_samples_ms),
                }
                for key, bucket in self.buckets.items()
            }

    def write_report(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = output_dir / f"{PROBE_FILE_PREFIX}{os.getpid()}{PROBE_FILE_SUFFIX}"
        temp_path = (
            output_dir / f"tmp_{PROBE_FILE_PREFIX}{os.getpid()}{PROBE_FILE_SUFFIX}"
        )
        payload = {
            "pid": os.getpid(),
            "slow_threshold_ms": self.slow_threshold_ms,
            "buckets": self.snapshot_buckets(),
        }
        temp_path.write_text(json.dumps(payload))
        temp_path.replace(final_path)
        return final_path


ACTIVE_RECORDER: StatementRecorder | None = None
ATEXIT_REGISTERED = False


def mark_statement(
    key: str, wall_start: float, cpu_start: float
) -> tuple[float, float]:
    """Record elapsed wall and thread CPU milliseconds and return fresh timestamps."""
    wall_end = time.perf_counter()
    cpu_end = time.thread_time()
    if ACTIVE_RECORDER is not None:
        ACTIVE_RECORDER.record(
            key,
            (wall_end - wall_start) * 1000.0,
            (cpu_end - cpu_start) * 1000.0,
        )
    else:
        pass
    return time.perf_counter(), time.thread_time()


def is_simple_expression(node: ast.expr) -> bool:
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    elif isinstance(node, ast.Attribute):
        return is_simple_expression(node.value)
    else:
        return False


def describe_statement(statement: ast.stmt) -> str:
    if isinstance(statement, ast.Assign):
        text = "= " + ", ".join(ast.unparse(target) for target in statement.targets)
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        text = "= " + ast.unparse(statement.target)
    elif isinstance(statement, ast.If):
        text = "if " + ast.unparse(statement.test)
    elif isinstance(statement, (ast.With, ast.AsyncWith)):
        items = ", ".join(ast.unparse(item.context_expr) for item in statement.items)
        text = f"with {items}"
    elif isinstance(statement, ast.Try):
        text = "try"
    elif isinstance(statement, ast.Expr):
        text = ast.unparse(statement.value)
    else:
        text = type(statement).__name__
    return " ".join(text.split())[:MAX_DESCRIPTION_CHARS]


def assign_temp(name: str, value: ast.expr, template: ast.stmt) -> ast.Assign:
    node = ast.Assign(
        targets=[ast.Name(id=name, ctx=ast.Store())],
        value=value,
    )
    return ast.copy_location(node, template)


def load_temp(name: str, template: ast.AST) -> ast.Name:
    return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), template)


def make_reset_statement(template: ast.AST) -> ast.Assign:
    node = ast.Assign(
        targets=[
            ast.Tuple(
                elts=[
                    ast.Name(id="statement_probe_wall", ctx=ast.Store()),
                    ast.Name(id="statement_probe_cpu", ctx=ast.Store()),
                ],
                ctx=ast.Store(),
            )
        ],
        value=ast.Tuple(
            elts=[
                ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="statement_probe_time", ctx=ast.Load()),
                        attr="perf_counter",
                        ctx=ast.Load(),
                    ),
                    args=[],
                    keywords=[],
                ),
                ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="statement_probe_time", ctx=ast.Load()),
                        attr="thread_time",
                        ctx=ast.Load(),
                    ),
                    args=[],
                    keywords=[],
                ),
            ],
            ctx=ast.Load(),
        ),
    )
    return ast.copy_location(node, template)


def make_mark_statement(key: str, template: ast.AST) -> ast.Assign:
    node = ast.Assign(
        targets=[
            ast.Tuple(
                elts=[
                    ast.Name(id="statement_probe_wall", ctx=ast.Store()),
                    ast.Name(id="statement_probe_cpu", ctx=ast.Store()),
                ],
                ctx=ast.Store(),
            )
        ],
        value=ast.Call(
            func=ast.Attribute(
                value=ast.Name(id="statement_probe_runtime", ctx=ast.Load()),
                attr="mark_statement",
                ctx=ast.Load(),
            ),
            args=[
                ast.Constant(value=key),
                ast.Name(id="statement_probe_wall", ctx=ast.Load()),
                ast.Name(id="statement_probe_cpu", ctx=ast.Load()),
            ],
            keywords=[],
        ),
    )
    return ast.copy_location(node, template)


def rewrite_return_statement(
    statement: ast.Return, qualname: str, counter: list[int]
) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    value = statement.value
    if value is None:
        out.append(
            make_mark_statement(f"{qualname} L{statement.lineno} return", statement)
        )
        out.append(statement)
        return out
    else:
        pass
    if isinstance(value, ast.Call):
        for arg_index, argument in enumerate(value.args):
            if not is_simple_expression(argument) and not isinstance(
                argument, ast.Starred
            ):
                temp_id = counter[0]
                counter[0] += 1
                temp_name = f"statement_probe_arg_{temp_id}"
                out.append(assign_temp(temp_name, argument, statement))
                out.append(
                    make_mark_statement(
                        f"{qualname} L{statement.lineno} return arg {arg_index}",
                        statement,
                    )
                )
                value.args[arg_index] = load_temp(temp_name, argument)
            else:
                pass
        for keyword in value.keywords:
            if keyword.arg is not None and not is_simple_expression(keyword.value):
                temp_id = counter[0]
                counter[0] += 1
                temp_name = f"statement_probe_kw_{keyword.arg}_{temp_id}"
                out.append(assign_temp(temp_name, keyword.value, statement))
                out.append(
                    make_mark_statement(
                        f"{qualname} L{statement.lineno} return {keyword.arg}=",
                        statement,
                    )
                )
                keyword.value = load_temp(temp_name, keyword.value)
            else:
                pass
    else:
        pass
    temp_id = counter[0]
    counter[0] += 1
    result_name = f"statement_probe_result_{temp_id}"
    out.append(assign_temp(result_name, value, statement))
    out.append(
        make_mark_statement(f"{qualname} L{statement.lineno} return value", statement)
    )
    out.append(
        ast.copy_location(ast.Return(value=load_temp(result_name, value)), statement)
    )
    return out


def rewrite_statement_block(
    statements: list[ast.stmt],
    qualname: str,
    *,
    recurse_branches: bool,
    counter: list[int],
) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for statement in statements:
        if isinstance(statement, ast.Return):
            out.extend(rewrite_return_statement(statement, qualname, counter))
        elif recurse_branches and isinstance(statement, ast.If):
            test_description = describe_statement(statement)
            if not is_simple_expression(statement.test):
                temp_id = counter[0]
                counter[0] += 1
                cond_name = f"statement_probe_cond_{temp_id}"
                out.append(assign_temp(cond_name, statement.test, statement))
                out.append(
                    make_mark_statement(
                        f"{qualname} L{statement.lineno} {test_description}",
                        statement,
                    )
                )
                statement.test = load_temp(cond_name, statement.test)
            else:
                out.append(make_reset_statement(statement))
            statement.body = rewrite_statement_block(
                statement.body,
                qualname,
                recurse_branches=True,
                counter=counter,
            )
            if statement.orelse:
                statement.orelse = rewrite_statement_block(
                    statement.orelse,
                    qualname,
                    recurse_branches=True,
                    counter=counter,
                )
            else:
                pass
            out.append(statement)
        elif recurse_branches and isinstance(statement, (ast.With, ast.AsyncWith)):
            with_description = describe_statement(statement)
            statement.body = [
                make_mark_statement(
                    f"{qualname} L{statement.lineno} {with_description} enter",
                    statement,
                ),
                *rewrite_statement_block(
                    statement.body,
                    qualname,
                    recurse_branches=True,
                    counter=counter,
                ),
            ]
            out.append(statement)
        elif recurse_branches and isinstance(statement, ast.Try):
            statement.body = rewrite_statement_block(
                statement.body,
                qualname,
                recurse_branches=True,
                counter=counter,
            )
            for handler in statement.handlers:
                handler.body = [
                    make_reset_statement(handler),
                    *rewrite_statement_block(
                        handler.body,
                        qualname,
                        recurse_branches=True,
                        counter=counter,
                    ),
                ]
            if statement.orelse:
                statement.orelse = rewrite_statement_block(
                    statement.orelse,
                    qualname,
                    recurse_branches=True,
                    counter=counter,
                )
            else:
                pass
            if statement.finalbody:
                statement.finalbody = [
                    make_reset_statement(statement),
                    *rewrite_statement_block(
                        statement.finalbody,
                        qualname,
                        recurse_branches=True,
                        counter=counter,
                    ),
                ]
            else:
                pass
            out.append(statement)
        else:
            out.append(statement)
            if not isinstance(statement, (ast.Raise, ast.Break, ast.Continue)):
                out.append(
                    make_mark_statement(
                        f"{qualname} L{statement.lineno} {describe_statement(statement)}",
                        statement,
                    )
                )
            else:
                pass
    return out


def rewrite_function_node(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
    *,
    recurse_branches: bool,
) -> None:
    body = list(function.body)
    prefix: list[ast.stmt] = []
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        prefix.append(body.pop(0))
    else:
        pass
    prefix.append(make_reset_statement(function))
    function.body = prefix + rewrite_statement_block(
        body, qualname, recurse_branches=recurse_branches, counter=[0]
    )


def instrument_body_nodes(
    statements: list[ast.stmt],
    parent_qualnames: list[str],
    target_qualnames: set[str],
    matched_qualnames: set[str],
    *,
    recurse_branches: bool,
) -> None:
    for node in statements:
        if isinstance(node, ast.ClassDef):
            instrument_body_nodes(
                node.body,
                [*parent_qualnames, node.name],
                target_qualnames,
                matched_qualnames,
                recurse_branches=recurse_branches,
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join([*parent_qualnames, node.name])
            if qualname in target_qualnames:
                rewrite_function_node(node, qualname, recurse_branches=recurse_branches)
                matched_qualnames.add(qualname)
            else:
                pass
        else:
            pass


def future_header_end_index(statements: list[ast.stmt]) -> int:
    index = 0
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        index = 1
    else:
        pass
    while index < len(statements):
        statement = statements[index]
        if isinstance(statement, ast.ImportFrom) and statement.module == "__future__":
            index += 1
        else:
            break
    return index


def rewrite_module_source(
    source: str,
    *,
    filename: str,
    target_qualnames: set[str],
    recurse_branches: bool = False,
) -> tuple[ast.Module, int]:
    """Rewrite targeted functions/methods in source AST and return (module, match_count)."""
    module = ast.parse(source, filename=filename)
    matched: set[str] = set()
    instrument_body_nodes(
        module.body,
        [],
        target_qualnames,
        matched,
        recurse_branches=recurse_branches,
    )
    missing = sorted(target_qualnames - matched)
    if missing:
        raise ValueError(f"Target symbol(s) {missing} not found in {filename}")
    else:
        pass
    import_runtime = ast.Import(
        names=[
            ast.alias(
                name="benchmarks.metrics.statement_probe",
                asname="statement_probe_runtime",
            )
        ]
    )
    import_time = ast.Import(
        names=[ast.alias(name="time", asname="statement_probe_time")]
    )
    insert_at = future_header_end_index(module.body)
    module.body[insert_at:insert_at] = [import_runtime, import_time]
    ast.fix_missing_locations(module)
    return module, len(matched)


class StatementProbeLoader(importlib.machinery.SourceFileLoader):
    """Source loader that compiles instrumented ASTs instead of cached bytecode."""

    def __init__(
        self,
        fullname: str,
        path: str,
        *,
        target_qualnames: set[str],
        recurse_branches: bool,
    ) -> None:
        super().__init__(fullname, path)
        self.target_qualnames = target_qualnames
        self.recurse_branches = recurse_branches

    def get_code(self, fullname: str) -> types.CodeType | None:
        source = self.get_source(fullname)
        if source is None:
            return None
        else:
            source_path = self.get_filename(fullname)
            module, _ = rewrite_module_source(
                source,
                filename=source_path,
                target_qualnames=self.target_qualnames,
                recurse_branches=self.recurse_branches,
            )
            return compile(module, source_path, "exec", dont_inherit=True)


class StatementProbeFinder(importlib.abc.MetaPathFinder):
    """Meta-path import hook that intercepts configured target modules in memory."""

    def __init__(
        self,
        targets_by_module: dict[str, set[str]],
        *,
        recurse_branches: bool,
    ) -> None:
        self.targets_by_module = targets_by_module
        self.recurse_branches = recurse_branches
        self.in_progress: set[str] = set()

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in self.targets_by_module or fullname in self.in_progress:
            return None
        else:
            pass
        self.in_progress.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        finally:
            self.in_progress.discard(fullname)
        if spec is None or not isinstance(
            spec.loader, importlib.machinery.SourceFileLoader
        ):
            return spec
        else:
            spec.loader = StatementProbeLoader(
                fullname,
                spec.loader.path,
                target_qualnames=self.targets_by_module[fullname],
                recurse_branches=self.recurse_branches,
            )
            return spec


def expect_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected JSON object for {context}")
    else:
        return value


def install_from_config(config_path: Path) -> StatementRecorder:
    """Install import-time AST probes and process flush hooks from config JSON."""
    global ACTIVE_RECORDER, ATEXIT_REGISTERED
    raw = expect_mapping(json.loads(config_path.read_text()), str(config_path))
    slow_raw = raw.get("slow_ms", DEFAULT_SLOW_MS)
    if not isinstance(slow_raw, (int, float)):
        raise ValueError("slow_ms must be numeric")
    else:
        pass
    output_dir_raw = raw.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        raise ValueError("output_dir must be a non-empty string")
    else:
        pass
    recurse_raw = raw.get("recurse_branches", False)
    if not isinstance(recurse_raw, bool):
        raise ValueError("recurse_branches must be a bool")
    else:
        pass
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list) or not targets_raw:
        raise ValueError("targets must be a non-empty list")
    else:
        pass
    targets_by_module: dict[str, set[str]] = defaultdict(set)
    for item in targets_raw:
        if not isinstance(item, str):
            raise ValueError(f"Target entry must be a string, got {item!r}")
        else:
            spec = parse_target_spec(item)
            targets_by_module[spec.module_name].add(spec.qualname)

    output_dir = Path(output_dir_raw)
    recorder = StatementRecorder(slow_threshold_ms=float(slow_raw))
    ACTIVE_RECORDER = recorder

    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=recorder.reset_after_fork)
    else:
        pass

    def flush() -> None:
        if ACTIVE_RECORDER is not None:
            ACTIVE_RECORDER.write_report(output_dir)
        else:
            pass

    if not ATEXIT_REGISTERED:
        atexit.register(flush)
        ATEXIT_REGISTERED = True
    else:
        pass

    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def handle_sigterm(signum: int, frame: types.FrameType | None) -> None:
        flush()
        if callable(previous_sigterm):
            previous_sigterm(signum, frame)
        elif previous_sigterm == signal.SIG_DFL:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
        else:
            pass

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, handle_sigterm)
    else:
        pass

    sys.meta_path = [
        finder
        for finder in sys.meta_path
        if not isinstance(finder, StatementProbeFinder)
    ]
    sys.meta_path.insert(
        0,
        StatementProbeFinder(dict(targets_by_module), recurse_branches=recurse_raw),
    )
    return recorder


def merge_bucket_json(merged: StatementBucket, incoming: Mapping[str, object]) -> None:
    count = incoming.get("count", 0)
    wall_sum = incoming.get("wall_sum_ms", 0.0)
    wall_max = incoming.get("wall_max_ms", 0.0)
    cpu_sum = incoming.get("cpu_sum_ms", 0.0)
    cpu_max = incoming.get("cpu_max_ms", 0.0)
    slow_count = incoming.get("slow_count", 0)
    slow_sum = incoming.get("slow_wall_sum_ms", 0.0)
    slow_max = incoming.get("slow_wall_max_ms", 0.0)
    samples = incoming.get("wall_samples_ms", [])
    if not (
        isinstance(count, int)
        and isinstance(wall_sum, (int, float))
        and isinstance(wall_max, (int, float))
        and isinstance(cpu_sum, (int, float))
        and isinstance(cpu_max, (int, float))
        and isinstance(slow_count, int)
        and isinstance(slow_sum, (int, float))
        and isinstance(slow_max, (int, float))
        and isinstance(samples, list)
    ):
        raise ValueError("Invalid bucket numeric fields in probe report")
    else:
        pass
    merged.count += count
    merged.wall_sum_ms += float(wall_sum)
    if float(wall_max) > merged.wall_max_ms:
        merged.wall_max_ms = float(wall_max)
    else:
        pass
    merged.cpu_sum_ms += float(cpu_sum)
    if float(cpu_max) > merged.cpu_max_ms:
        merged.cpu_max_ms = float(cpu_max)
    else:
        pass
    merged.slow_count += slow_count
    merged.slow_wall_sum_ms += float(slow_sum)
    if float(slow_max) > merged.slow_wall_max_ms:
        merged.slow_wall_max_ms = float(slow_max)
    else:
        pass
    for sample in samples:
        if isinstance(sample, (int, float)):
            merged.wall_samples_ms.append(float(sample))
        else:
            pass


def load_and_merge_reports(output_dir: Path) -> tuple[list[StatementSummary], float]:
    """Merge all per-process probe_*.json files in output_dir into sorted summaries."""
    probe_paths = sorted(output_dir.glob(f"{PROBE_FILE_PREFIX}*{PROBE_FILE_SUFFIX}"))
    merged_by_key: dict[str, StatementBucket] = {}
    slow_threshold_ms = DEFAULT_SLOW_MS
    for probe_path in probe_paths:
        raw = expect_mapping(json.loads(probe_path.read_text()), str(probe_path))
        threshold_raw = raw.get("slow_threshold_ms")
        if isinstance(threshold_raw, (int, float)):
            slow_threshold_ms = float(threshold_raw)
        else:
            pass
        buckets_raw = expect_mapping(raw.get("buckets", {}), f"{probe_path}:buckets")
        for key, bucket_value in buckets_raw.items():
            bucket = merged_by_key.get(key)
            if bucket is None:
                bucket = StatementBucket()
                merged_by_key[key] = bucket
            else:
                pass
            merge_bucket_json(
                bucket, expect_mapping(bucket_value, f"{probe_path}:{key}")
            )
    summaries: list[StatementSummary] = []
    for key, bucket in merged_by_key.items():
        if bucket.count == 0:
            continue
        else:
            pass
        sorted_samples = sorted(bucket.wall_samples_ms)
        slow_mean = (
            bucket.slow_wall_sum_ms / bucket.slow_count
            if bucket.slow_count > 0
            else 0.0
        )
        summaries.append(
            StatementSummary(
                key=key,
                count=bucket.count,
                wall_total_ms=bucket.wall_sum_ms,
                wall_mean_ms=bucket.wall_sum_ms / bucket.count,
                wall_p50_ms=compute_percentile(sorted_samples, 0.50),
                wall_p90_ms=compute_percentile(sorted_samples, 0.90),
                wall_max_ms=bucket.wall_max_ms,
                cpu_mean_ms=bucket.cpu_sum_ms / bucket.count,
                slow_count=bucket.slow_count,
                slow_wall_mean_ms=slow_mean,
            )
        )
    summaries.sort(key=lambda item: item.wall_total_ms, reverse=True)
    return summaries, slow_threshold_ms


def write_summary_json(
    output_dir: Path,
    summaries: list[StatementSummary],
    *,
    slow_threshold_ms: float,
) -> Path:
    summary_path = output_dir / SUMMARY_FILE_NAME
    payload = {
        "slow_threshold_ms": slow_threshold_ms,
        "statements": [
            {
                "key": item.key,
                "count": item.count,
                "wall_total_ms": item.wall_total_ms,
                "wall_mean_ms": item.wall_mean_ms,
                "wall_p50_ms": item.wall_p50_ms,
                "wall_p90_ms": item.wall_p90_ms,
                "wall_max_ms": item.wall_max_ms,
                "cpu_mean_ms": item.cpu_mean_ms,
                "slow_count": item.slow_count,
                "slow_wall_mean_ms": item.slow_wall_mean_ms,
            }
            for item in summaries
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    return summary_path


def format_statement_table(
    summaries: list[StatementSummary],
    *,
    slow_threshold_ms: float,
    top_n: int | None = None,
) -> str:
    """Format merged statement timings as a Markdown table."""
    rows = summaries[:top_n] if top_n is not None else summaries
    header = (
        f"Statement timings (slow >= {slow_threshold_ms:.2f} ms):\n\n"
        "| statement | count | total ms | mean ms | p50 ms | p90 ms | max ms | cpu mean ms | slow count | slow mean ms |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    if not rows:
        return (
            header
            + "| (none) | 0 | 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 |\n"
        )
    else:
        lines = [
            f"| {item.key.replace('|', '/')} | {item.count} | {item.wall_total_ms:.2f} | "
            f"{item.wall_mean_ms:.3f} | {item.wall_p50_ms:.3f} | {item.wall_p90_ms:.3f} | "
            f"{item.wall_max_ms:.3f} | {item.cpu_mean_ms:.3f} | {item.slow_count} | {item.slow_wall_mean_ms:.3f} |"
            for item in rows
        ]
        return header + "\n".join(lines) + "\n"


def render_sitecustomize_source(repo_root: Path, config_path: Path) -> str:
    return (
        "from __future__ import annotations\n"
        "import importlib.util\n"
        "import os\n"
        "from pathlib import Path\n"
        "import sys\n\n"
        "HOOK_PARENT = Path(__file__).resolve().parent\n"
        f"REPO_ROOT = {str(repo_root)!r}\n"
        "if REPO_ROOT not in sys.path:\n"
        "    sys.path.append(REPO_ROOT)\n"
        "else:\n"
        "    pass\n"
        f"CONFIG_RAW = os.environ.get({CONFIG_ENV_VAR!r}, {str(config_path)!r})\n"
        "from benchmarks.metrics.statement_probe import install_from_config\n"
        "install_from_config(Path(CONFIG_RAW))\n"
        "remaining_paths = [\n"
        "    entry for entry in sys.path if entry and Path(entry).resolve() != HOOK_PARENT\n"
        "]\n"
        "chained_spec = importlib.util.find_spec('sitecustomize', remaining_paths)\n"
        "if chained_spec is not None and chained_spec.loader is not None:\n"
        "    chained_module = importlib.util.module_from_spec(chained_spec)\n"
        "    chained_spec.loader.exec_module(chained_module)\n"
        "else:\n"
        "    pass\n"
    )


def build_child_environment(
    hook_dir: Path, repo_root: Path, config_path: Path
) -> dict[str, str]:
    env = dict(os.environ)
    env[CONFIG_ENV_VAR] = str(config_path)
    existing = env.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part] if existing else []
    new_parts = [str(hook_dir), *parts]
    if str(repo_root) not in parts:
        new_parts.append(str(repo_root))
    else:
        pass
    env["PYTHONPATH"] = os.pathsep.join(new_parts)
    return env


def run_probed_command(
    *,
    targets: list[str],
    output_dir: Path,
    slow_ms: float,
    recurse_branches: bool,
    top_n: int | None,
    command: list[str],
) -> int:
    for target in targets:
        parse_target_spec(target)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob(f"{PROBE_FILE_PREFIX}*{PROBE_FILE_SUFFIX}"):
        stale.unlink()
    config_path = (output_dir / CONFIG_FILE_NAME).resolve()
    config_path.write_text(
        json.dumps(
            {
                "targets": targets,
                "output_dir": str(output_dir.resolve()),
                "slow_ms": slow_ms,
                "recurse_branches": recurse_branches,
            },
            indent=2,
        )
        + "\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    hook_dir = Path(tempfile.mkdtemp(prefix="statement_probe_"))
    try:
        (hook_dir / "sitecustomize.py").write_text(
            render_sitecustomize_source(repo_root, config_path)
        )
        child_env = build_child_environment(hook_dir, repo_root, config_path)
        returncode = subprocess.run(command, env=child_env, check=False).returncode
    finally:
        shutil.rmtree(hook_dir, ignore_errors=True)
    summaries, resolved_slow_ms = load_and_merge_reports(output_dir)
    write_summary_json(output_dir, summaries, slow_threshold_ms=resolved_slow_ms)
    print(
        format_statement_table(
            summaries, slow_threshold_ms=resolved_slow_ms, top_n=top_n
        ),
        end="",
    )
    return returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Time every statement inside target Python functions across subprocesses without editing files on disk.",
        usage="%(prog)s --target MODULE:QUALNAME --output-dir DIR [--slow-ms MS] [--recurse-branches] [--top N] -- COMMAND ...",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target function or method as MODULE:QUALNAME, such as sglang_omni.models.minicpm_o.session_adapters:ThinkerAdapter.build",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory to write config.json, probe_<pid>.json, and summary.json",
    )
    parser.add_argument(
        "--slow-ms",
        type=float,
        default=DEFAULT_SLOW_MS,
        help="Threshold in milliseconds to count an execution under slow_count (default: 0.1)",
    )
    parser.add_argument(
        "--recurse-branches",
        action="store_true",
        help="Also time statements inside if/with/try blocks (loops stay timed as one outer statement)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Print at most N rows sorted by total wall time",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Merge and print existing probe_<pid>.json files from this directory without running a command",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to execute under the probe, after --",
    )
    args = parser.parse_args(argv)
    if args.report is not None:
        summaries, resolved_slow_ms = load_and_merge_reports(args.report)
        write_summary_json(args.report, summaries, slow_threshold_ms=resolved_slow_ms)
        print(
            format_statement_table(
                summaries, slow_threshold_ms=resolved_slow_ms, top_n=args.top
            ),
            end="",
        )
        return 0
    else:
        pass
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.target:
        parser.error("pass at least one --target MODULE:QUALNAME or use --report DIR")
    elif args.output_dir is None:
        parser.error("pass --output-dir DIR when running a command")
    elif not command:
        parser.error("give the command to run after --")
    else:
        return run_probed_command(
            targets=args.target,
            output_dir=args.output_dir,
            slow_ms=args.slow_ms,
            recurse_branches=args.recurse_branches,
            top_n=args.top,
            command=command,
        )


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
