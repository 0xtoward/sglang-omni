# SPDX-License-Identifier: Apache-2.0
"""Partition selected pytest files and oversized modules by estimated execution time."""

from __future__ import annotations

import fnmatch
import inspect
import json
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sglang.test.ci.ci_register import CIRegistry, HWBackend, auto_partition

SPLIT_TARGET_RATIO = 0.45
MIN_OVERSIZED_FILE_SECONDS = 30.0
SHARED_FIXTURE_SCOPES = frozenset({"session", "package", "module"})
NON_SPLIT_MARKER_NAME = "no_partition_split"
NON_REPO_PATH_PARTS = frozenset({".venv", "venv", "site-packages", "dist-packages"})


@dataclass(frozen=True)
class PartitionPlan:
    selected_files: frozenset[Path]
    unselected_files: frozenset[Path]
    oversized_files: frozenset[Path]
    selected_ancestor_dirs: frozenset[Path]
    scanned_roots: frozenset[Path]
    partition_size: int
    normal_loads: tuple[float, ...]
    file_durations: dict[str, float]
    item_durations: dict[str, float]


PARTITION_PLAN_KEY = pytest.StashKey[PartitionPlan]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--auto-partition-id", type=int, required=True)
    parser.addoption("--auto-partition-size", type=int, required=True)
    parser.addoption("--partition-model-file", type=Path, required=True)


def load_duration_model(
    duration_path: Path,
) -> tuple[dict[str, float], dict[str, float]]:
    with duration_path.open(encoding="utf-8") as duration_file:
        raw_durations: dict[str, float] = json.load(duration_file)
    file_durations: dict[str, float] = {}
    item_durations: dict[str, float] = {}
    for key, value in raw_durations.items():
        if "::" in key:
            item_durations[key] = float(value)
        else:
            file_durations[key] = float(value)
    return file_durations, item_durations


def matches_any_pattern(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def discover_candidate_files(
    config: pytest.Config,
) -> tuple[set[Path], set[Path]] | None:
    rootpath = config.rootpath.resolve()
    invocation_dir = config.invocation_params.dir.resolve()
    raw_targets = list(config.args)
    if not raw_targets:
        testpaths = list(config.getini("testpaths"))
        raw_targets = testpaths if testpaths else [str(invocation_dir)]
    else:
        pass
    python_files = tuple(config.getini("python_files"))
    norecursedirs = tuple(config.getini("norecursedirs"))
    discovered_files: set[Path] = set()
    scanned_roots: set[Path] = set()
    for raw_arg in raw_targets:
        path_text = raw_arg.split("::", 1)[0]
        candidate = Path(path_text)
        if not candidate.is_absolute():
            candidate = invocation_dir / candidate
        else:
            pass
        candidate = candidate.resolve()
        if candidate.is_file():
            if not candidate.is_relative_to(rootpath):
                return None
            else:
                pass
            discovered_files.add(candidate)
        elif candidate.is_dir():
            if not candidate.is_relative_to(rootpath):
                return None
            else:
                pass
            scanned_roots.add(candidate)
            for dirpath, dirnames, filenames in os.walk(candidate, followlinks=False):
                dirnames[:] = sorted(
                    dirname
                    for dirname in dirnames
                    if not matches_any_pattern(dirname, norecursedirs)
                )
                for filename in sorted(filenames):
                    if matches_any_pattern(filename, python_files):
                        discovered_files.add((Path(dirpath) / filename).resolve())
                    else:
                        pass
        else:
            continue
    return discovered_files, scanned_roots


def partition_rel_paths(
    rel_paths: set[str],
    file_durations: dict[str, float],
    partition_id: int,
    partition_size: int,
) -> set[str]:
    test_files = [
        CIRegistry(
            backend=HWBackend.CPU,
            filename=file_path,
            est_time=file_durations.get(file_path, 1.0),
        )
        for file_path in sorted(rel_paths)
    ]
    return {
        test_file.filename
        for test_file in auto_partition(test_files, partition_id, partition_size)
    }


def plan_normal_and_oversized_files(
    all_rel_paths: set[str],
    file_durations: dict[str, float],
    item_durations: dict[str, float],
    partition_id: int,
    partition_size: int,
) -> tuple[set[str], set[str], set[str], tuple[float, ...]]:
    total_est = sum(file_durations.get(rel, 1.0) for rel in all_rel_paths)
    split_threshold = max(
        MIN_OVERSIZED_FILE_SECONDS, SPLIT_TARGET_RATIO * (total_est / partition_size)
    )
    oversized_rel_paths = {
        rel
        for rel in all_rel_paths
        if partition_size > 1 and file_durations.get(rel, 1.0) > split_threshold
    }
    if not oversized_rel_paths:
        selected_rel = partition_rel_paths(
            all_rel_paths, file_durations, partition_id, partition_size
        )
        unselected_rel = all_rel_paths - selected_rel
        return selected_rel, unselected_rel, set(), (0.0,) * partition_size
    else:
        pass

    normal_rel_paths = all_rel_paths - oversized_rel_paths
    provisional_oversized_units: list[tuple[str, float]] = []
    for rel in sorted(oversized_rel_paths):
        prefix = f"{rel}::"
        matching_items = [
            (nodeid, dur)
            for nodeid, dur in item_durations.items()
            if nodeid.startswith(prefix)
        ]
        if matching_items:
            provisional_oversized_units.extend(sorted(matching_items))
        else:
            provisional_oversized_units.append((rel, file_durations.get(rel, 1.0)))

    loads = [0.0] * partition_size
    for _, unit_weight in sorted(
        provisional_oversized_units, key=lambda unit: (-unit[1], unit[0])
    ):
        bucket = min(range(partition_size), key=loads.__getitem__)
        loads[bucket] += unit_weight

    normal_assignments: list[set[str]] = [set() for _ in range(partition_size)]
    normal_loads = [0.0] * partition_size
    for rel in sorted(
        normal_rel_paths, key=lambda path: (-file_durations.get(path, 1.0), path)
    ):
        est = file_durations.get(rel, 1.0)
        bucket = min(range(partition_size), key=loads.__getitem__)
        normal_assignments[bucket].add(rel)
        loads[bucket] += est
        normal_loads[bucket] += est

    selected_normal_rel = normal_assignments[partition_id]
    unselected_normal_rel = normal_rel_paths - selected_normal_rel
    return (
        selected_normal_rel,
        unselected_normal_rel,
        oversized_rel_paths,
        tuple(normal_loads),
    )


def build_partition_plan(
    config: pytest.Config, partition_id: int, partition_size: int
) -> PartitionPlan | None:
    duration_path: Path = config.getoption("--partition-model-file")
    file_durations, item_durations = load_duration_model(duration_path)
    discovered = discover_candidate_files(config)
    if discovered is None:
        return None
    else:
        pass
    discovered_files, scanned_roots = discovered
    rootpath = config.rootpath.resolve()
    path_by_rel = {
        file_path.relative_to(rootpath).as_posix(): file_path
        for file_path in discovered_files
    }
    selected_normal_rel, unselected_normal_rel, oversized_rel, normal_loads = (
        plan_normal_and_oversized_files(
            set(path_by_rel),
            file_durations,
            item_durations,
            partition_id,
            partition_size,
        )
    )
    selected_files = frozenset(path_by_rel[rel] for rel in selected_normal_rel)
    unselected_files = frozenset(path_by_rel[rel] for rel in unselected_normal_rel)
    oversized_files = frozenset(path_by_rel[rel] for rel in oversized_rel)
    selected_ancestor_dirs: set[Path] = set()
    for file_path in selected_files | oversized_files:
        current = file_path.parent
        while True:
            selected_ancestor_dirs.add(current)
            if current == rootpath or current.parent == current:
                break
            else:
                current = current.parent
    return PartitionPlan(
        selected_files=selected_files,
        unselected_files=unselected_files,
        oversized_files=oversized_files,
        selected_ancestor_dirs=frozenset(selected_ancestor_dirs),
        scanned_roots=frozenset(scanned_roots),
        partition_size=partition_size,
        normal_loads=normal_loads,
        file_durations=file_durations,
        item_durations=item_durations,
    )


def pytest_configure(config: pytest.Config) -> None:
    partition_id = config.getoption("--auto-partition-id")
    partition_size = config.getoption("--auto-partition-size")
    if partition_size <= 0:
        raise pytest.UsageError("--auto-partition-size must be positive.")
    elif not 0 <= partition_id < partition_size:
        raise pytest.UsageError(
            f"--auto-partition-id must be in range [0, {partition_size})."
        )
    else:
        pass
    plan = build_partition_plan(config, partition_id, partition_size)
    if plan is not None:
        config.stash[PARTITION_PLAN_KEY] = plan
    else:
        pass


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    plan = config.stash.get(PARTITION_PLAN_KEY, None)
    if plan is None:
        return None
    else:
        pass
    resolved = collection_path.resolve()
    if resolved in plan.unselected_files:
        return True
    else:
        pass
    if resolved.is_dir() and any(
        resolved == root or resolved.is_relative_to(root) for root in plan.scanned_roots
    ):
        if resolved not in plan.selected_ancestor_dirs:
            return True
        else:
            pass
    else:
        pass
    return None


def is_repo_fixture(fixturedef: Any, rootpath: Path) -> bool:
    """Return True if fixturedef originates inside rootpath rather than a plugin."""
    func = getattr(fixturedef, "func", None)
    if func is None:
        return False
    else:
        pass
    target = inspect.unwrap(func)
    raw_path = inspect.getsourcefile(target)
    if raw_path is None:
        code = getattr(target, "__code__", None)
        raw_path = code.co_filename if code is not None else None
    else:
        pass
    if raw_path is None:
        return False
    else:
        pass
    resolved = Path(raw_path).resolve()
    if not resolved.is_relative_to(rootpath):
        return False
    else:
        rel_parts = resolved.relative_to(rootpath).parts
        return not any(part in NON_REPO_PATH_PARTS for part in rel_parts)


def classify_file_split_mode(file_items: Sequence[pytest.Item], rootpath: Path) -> str:
    """Choose the finest safe splitting granularity ('file', 'class', or 'item')."""
    if not file_items:
        return "file"
    else:
        pass
    fixture_manager = getattr(file_items[0].session, "_fixturemanager", None)
    has_class_scope = False
    for item in file_items:
        if item.get_closest_marker(NON_SPLIT_MARKER_NAME) is not None:
            return "file"
        else:
            pass
        for marker in item.iter_markers(name="asyncio"):
            loop_scope = marker.kwargs.get("loop_scope")
            if loop_scope in SHARED_FIXTURE_SCOPES:
                return "file"
            elif loop_scope == "class":
                has_class_scope = True
            else:
                pass
        if fixture_manager is None:
            continue
        else:
            pass
        seen_fixtures: set[str] = set()
        pending = list(getattr(item, "fixturenames", ()))
        while pending:
            fixture_name = pending.pop()
            if fixture_name in seen_fixtures:
                continue
            else:
                pass
            seen_fixtures.add(fixture_name)
            fixturedefs = fixture_manager.getfixturedefs(fixture_name, item)
            if not fixturedefs:
                continue
            else:
                pass
            fixturedef = fixturedefs[-1]
            if is_repo_fixture(fixturedef, rootpath):
                if fixturedef.scope in SHARED_FIXTURE_SCOPES:
                    return "file"
                elif fixturedef.scope == "class":
                    has_class_scope = True
                else:
                    pass
            else:
                pass
            for dep_name in getattr(fixturedef, "argnames", ()):
                if dep_name not in seen_fixtures:
                    pending.append(dep_name)
                else:
                    pass
    if has_class_scope:
        return "class"
    else:
        return "item"


def build_oversized_units(
    oversized_items_by_file: dict[str, list[pytest.Item]],
    rootpath: Path,
    file_durations: dict[str, float],
    item_durations: dict[str, float],
) -> list[tuple[str, float, list[pytest.Item]]]:
    """Decompose oversized files into safe LPT scheduling units."""
    units: list[tuple[str, float, list[pytest.Item]]] = []
    for rel_path in sorted(oversized_items_by_file):
        file_items = oversized_items_by_file[rel_path]
        file_est = file_durations.get(rel_path, 1.0)
        fallback_est = max(1.0, file_est / len(file_items))
        split_mode = classify_file_split_mode(file_items, rootpath)
        if split_mode == "file":
            units.append((rel_path, file_est, file_items))
        elif split_mode == "class":
            grouped: dict[str, list[pytest.Item]] = defaultdict(list)
            for item in file_items:
                group_key = (
                    item.nodeid.rsplit("::", 1)[0]
                    if getattr(item, "cls", None) is not None
                    else item.nodeid
                )
                grouped[group_key].append(item)
            for group_key in sorted(grouped):
                group_items = grouped[group_key]
                group_weight = sum(
                    item_durations.get(item.nodeid, fallback_est)
                    for item in group_items
                )
                units.append((group_key, group_weight, group_items))
        else:
            for item in file_items:
                units.append(
                    (
                        item.nodeid,
                        item_durations.get(item.nodeid, fallback_est),
                        [item],
                    )
                )
    return units


def apply_item_selection(
    config: pytest.Config, items: list[pytest.Item], keep_mask: list[bool]
) -> None:
    selected_items: list[pytest.Item] = []
    deselected_items: list[pytest.Item] = []
    for item, keep in zip(items, keep_mask):
        if keep:
            selected_items.append(item)
        else:
            deselected_items.append(item)
    if deselected_items:
        config.hook.pytest_deselected(items=deselected_items)
    else:
        pass
    items[:] = selected_items


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    partition_id = config.getoption("--auto-partition-id")
    partition_size = config.getoption("--auto-partition-size")
    rootpath = config.rootpath.resolve()
    plan = config.stash.get(PARTITION_PLAN_KEY, None)
    if plan is None:
        duration_path: Path = config.getoption("--partition-model-file")
        file_durations, _ = load_duration_model(duration_path)
        file_paths = {
            item.path.resolve().relative_to(rootpath).as_posix() for item in items
        }
        selected_paths = partition_rel_paths(
            file_paths, file_durations, partition_id, partition_size
        )
        apply_item_selection(
            config,
            items,
            [
                item.path.resolve().relative_to(rootpath).as_posix() in selected_paths
                for item in items
            ],
        )
        return
    else:
        pass

    oversized_items_by_file: dict[str, list[pytest.Item]] = defaultdict(list)
    unexpected_rel_paths: set[str] = set()
    for item in items:
        resolved = item.path.resolve()
        if resolved in plan.oversized_files:
            rel_path = resolved.relative_to(rootpath).as_posix()
            oversized_items_by_file[rel_path].append(item)
        elif (
            resolved not in plan.selected_files
            and resolved not in plan.unselected_files
        ):
            unexpected_rel_paths.add(resolved.relative_to(rootpath).as_posix())
        else:
            pass

    selected_oversized_item_ids: set[int] = set()
    if oversized_items_by_file:
        units = build_oversized_units(
            oversized_items_by_file,
            rootpath,
            plan.file_durations,
            plan.item_durations,
        )
        loads = list(plan.normal_loads)
        for _, unit_weight, unit_items in sorted(
            units, key=lambda unit: (-unit[1], unit[0])
        ):
            bucket = min(range(partition_size), key=loads.__getitem__)
            loads[bucket] += unit_weight
            if bucket == partition_id:
                for unit_item in unit_items:
                    selected_oversized_item_ids.add(id(unit_item))
            else:
                pass
    else:
        pass

    selected_unexpected_rel_paths = (
        partition_rel_paths(
            unexpected_rel_paths,
            plan.file_durations,
            partition_id,
            partition_size,
        )
        if unexpected_rel_paths
        else set()
    )

    keep_mask: list[bool] = []
    for item in items:
        resolved = item.path.resolve()
        if resolved in plan.selected_files:
            keep_mask.append(True)
        elif resolved in plan.unselected_files:
            keep_mask.append(False)
        elif resolved in plan.oversized_files:
            keep_mask.append(id(item) in selected_oversized_item_ids)
        else:
            keep_mask.append(
                resolved.relative_to(rootpath).as_posix()
                in selected_unexpected_rel_paths
            )
    apply_item_selection(config, items, keep_mask)
