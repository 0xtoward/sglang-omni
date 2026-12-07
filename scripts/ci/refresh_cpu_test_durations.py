#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate and validate CPU unit-test duration models from CI JUnit XML artifacts."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as element_tree
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_REPO = "sgl-project/sglang-omni"
DEFAULT_WORKFLOW = "omni-ci.yaml"
DEFAULT_LOOKBACK_DAYS = 14
DEFAULT_MAX_RUNS = 10
DEFAULT_MIN_RUNS = 3
DEFAULT_MIN_FILE_SAMPLES = 3
DEFAULT_EXPECTED_PARTITIONS = 8
DEFAULT_ITEM_SPLIT_THRESHOLD_SECONDS = 90.0
DEFAULT_TRUSTED_SOURCES = "main_and_merged_pr"
DEFAULT_FALLBACK_MODEL = Path(".github/unit_test_durations.json")
DEFAULT_MIN_VALID_FILES = 100
DEFAULT_MAX_MODEL_BYTES = 524288
DEFAULT_MAX_DURATION_SECONDS = 3600.0
RETRY_LOG_ATTEMPT_PATTERN = re.compile(r"attempt-(\d+)\.log$")
CPU_ARTIFACT_NAME_PATTERN = re.compile(r"^cpu-partition-(\d+)-attempt-(\d+)$")
PR_DISPLAY_TITLE_PATTERN = re.compile(r"PR\s+#(\d+)\s+@\s+([0-9a-fA-F]{7,40})")
RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from automatically following cross-origin redirects with auth headers."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


@dataclass(frozen=True, kw_only=True)
class ShardSample:
    """Measured durations parsed from one partition JUnit XML artifact."""

    partition_id: int
    attempt: int
    retried: bool
    file_durations: dict[str, float]
    node_durations: dict[str, float]


@dataclass(frozen=True, kw_only=True)
class RefreshReport:
    """Aggregated duration model and summary metrics from historical CI runs."""

    model: dict[str, float]
    sampled_run_ids: list[int]
    clean_shard_count: int
    retried_shard_count: int
    file_count: int
    item_entry_count: int
    summary_markdown: str


def resolve_github_token(explicit_token: str | None = None) -> str:
    """Resolve a GitHub token from CLI args, environment, or local gh CLI."""
    if explicit_token:
        return explicit_token.strip()
    else:
        pass
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        token = os.environ.get(env_name, "").strip()
        if token:
            return token
        else:
            pass
    try:
        completed = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_iso_timestamp(raw_timestamp: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware datetime."""
    normalized = raw_timestamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    else:
        pass
    return datetime.fromisoformat(normalized)


def http_request_bytes(
    url: str,
    headers: dict[str, str],
    follow_redirects: bool = True,
    max_attempts: int = 4,
    timeout_seconds: float = 30.0,
) -> bytes:
    """Fetch raw bytes from an HTTP endpoint with bounded retries on transient faults."""
    opener = (
        urllib.request.build_opener()
        if follow_redirects
        else urllib.request.build_opener(NoRedirectHandler())
    )
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if not follow_redirects and exc.code in (301, 302, 303, 307, 308):
                raise
            elif exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt + 1 < max_attempts:
                last_error = exc
            else:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                raise
            else:
                pass
        time.sleep(min(4.0, 0.8 * (attempt + 1)))
    assert last_error is not None
    raise last_error


def github_api_get_json(api_path: str, token: str) -> Any:
    """Perform a GET request against the GitHub REST API and decode JSON."""
    url = (
        api_path
        if api_path.startswith("https://")
        else f"https://api.github.com/{api_path.lstrip('/')}"
    )
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "sglang-omni-refresh-durations",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        pass
    payload = http_request_bytes(url, headers=headers, follow_redirects=True)
    return json.loads(payload.decode("utf-8"))


def download_artifact_zip_bytes(repo: str, artifact_id: int, token: str) -> bytes:
    """Download a workflow artifact zip, stripping Authorization across redirects."""
    api_url = f"https://api.github.com/repos/{repo}/actions/artifacts/{artifact_id}/zip"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "sglang-omni-refresh-durations",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        pass
    opener = urllib.request.build_opener(NoRedirectHandler())
    location: str | None = None
    for attempt in range(4):
        request = urllib.request.Request(api_url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=20.0) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location")
                break
            elif exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt + 1 < 4:
                time.sleep(1.0 * (attempt + 1))
            else:
                raise
    if not location:
        raise RuntimeError(
            f"Missing redirect location for artifact {artifact_id} in {repo}."
        )
    else:
        pass
    return http_request_bytes(
        location,
        headers={"User-Agent": "sglang-omni-refresh-durations"},
        follow_redirects=True,
        max_attempts=4,
        timeout_seconds=30.0,
    )


def resolve_testcase_node(
    classname: str, testcase_name: str, repo_root: Path
) -> tuple[str, str] | None:
    """Resolve JUnit (classname, name) to (repo_rel_file, pytest_nodeid) on repo_root."""
    if not classname or not testcase_name:
        return None
    else:
        pass
    segments = classname.split(".")
    for boundary in range(len(segments), 0, -1):
        rel_candidate = "/".join(segments[:boundary]) + ".py"
        if (repo_root / rel_candidate).is_file():
            suffix_parts = [part for part in segments[boundary:] if part]
            node_parts = [rel_candidate, *suffix_parts, testcase_name]
            return rel_candidate, "::".join(node_parts)
        else:
            pass
    return None


def parse_partition_artifact_zip(
    raw_zip: bytes, partition_id: int, attempt: int, repo_root: Path
) -> ShardSample | None:
    """Extract per-file and per-node durations from one partition artifact zip."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
            names = archive.namelist()
            xml_members = [name for name in names if name.endswith("unit-test.xml")]
            if not xml_members:
                return None
            else:
                pass
            has_retry_log = False
            for member in names:
                match = RETRY_LOG_ATTEMPT_PATTERN.search(member)
                if match is not None and int(match.group(1)) > 1:
                    has_retry_log = True
                    break
                else:
                    pass
            xml_bytes = archive.read(xml_members[0])
    except (zipfile.BadZipFile, OSError):
        return None

    try:
        root = element_tree.fromstring(xml_bytes)
    except element_tree.ParseError:
        return None

    testsuite = root if root.tag == "testsuite" else root.find("testsuite")
    if testsuite is None:
        return None
    else:
        pass
    failures = int(testsuite.attrib.get("failures", "0") or "0")
    errors = int(testsuite.attrib.get("errors", "0") or "0")
    if failures > 0 or errors > 0:
        return None
    else:
        pass

    file_durations: dict[str, float] = defaultdict(float)
    node_durations: dict[str, float] = defaultdict(float)
    for testcase in root.iter("testcase"):
        resolved = resolve_testcase_node(
            testcase.attrib.get("classname", ""),
            testcase.attrib.get("name", ""),
            repo_root,
        )
        if resolved is None:
            continue
        else:
            pass
        rel_file, nodeid = resolved
        try:
            elapsed = float(testcase.attrib.get("time", "0") or "0")
        except ValueError:
            continue
        if not math.isfinite(elapsed) or elapsed < 0.0:
            continue
        else:
            pass
        file_durations[rel_file] += elapsed
        node_durations[nodeid] += elapsed

    return ShardSample(
        partition_id=partition_id,
        attempt=attempt,
        retried=(attempt > 1) or has_retry_log,
        file_durations=dict(file_durations),
        node_durations=dict(node_durations),
    )


def extract_pr_ref_from_run(run: dict[str, Any]) -> tuple[int, str] | None:
    """Extract (pr_number, expected_head_sha) from a workflow run payload."""
    pull_requests = run.get("pull_requests") or []
    if pull_requests:
        first_pr = pull_requests[0]
        pr_number = first_pr.get("number")
        head_sha = (first_pr.get("head") or {}).get("sha")
        if isinstance(pr_number, int) and isinstance(head_sha, str) and head_sha:
            return pr_number, head_sha
        else:
            pass
    else:
        pass
    title = str(run.get("display_title") or "")
    match = PR_DISPLAY_TITLE_PATTERN.search(title)
    if match is not None:
        return int(match.group(1)), match.group(2)
    else:
        pass
    return None


def is_trusted_run(
    run: dict[str, Any],
    repo: str,
    token: str,
    trusted_sources: str,
    pr_cache: dict[int, tuple[bool, str]],
) -> bool:
    """Return whether a green workflow run matches the configured trust policy."""
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        return False
    else:
        pass
    if trusted_sources == "all":
        return True
    else:
        pass
    if run.get("head_branch") == "main" and run.get("event") in {
        "workflow_dispatch",
        "schedule",
        "push",
    }:
        return True
    else:
        pass
    if (
        trusted_sources != "main_and_merged_pr"
        or run.get("event") != "pull_request_target"
    ):
        return False
    else:
        pass

    pr_ref = extract_pr_ref_from_run(run)
    if pr_ref is None:
        return False
    else:
        pass
    pr_number, expected_sha = pr_ref
    if pr_number not in pr_cache:
        pr_data = github_api_get_json(f"repos/{repo}/pulls/{pr_number}", token)
        merged = bool(pr_data.get("merged"))
        head_sha = str((pr_data.get("head") or {}).get("sha") or "")
        pr_cache[pr_number] = (merged, head_sha)
    else:
        pass
    merged, head_sha = pr_cache[pr_number]
    return merged and head_sha.startswith(expected_sha)


def select_latest_partition_artifacts(
    artifacts: Sequence[dict[str, Any]], expected_partitions: int
) -> dict[int, tuple[int, int]] | None:
    """Map partition index -> (attempt, artifact_id) when all partitions are present."""
    by_partition: dict[int, tuple[int, int]] = {}
    for artifact in artifacts:
        if artifact.get("expired"):
            continue
        else:
            pass
        match = CPU_ARTIFACT_NAME_PATTERN.match(str(artifact.get("name") or ""))
        if match is None:
            continue
        else:
            pass
        partition_id = int(match.group(1))
        attempt = int(match.group(2))
        artifact_id = int(artifact["id"])
        if partition_id not in by_partition or attempt > by_partition[partition_id][0]:
            by_partition[partition_id] = (attempt, artifact_id)
        else:
            pass
    if set(by_partition) != set(range(expected_partitions)):
        return None
    else:
        pass
    return by_partition


def simulate_lpt_makespan(
    file_paths: Sequence[str],
    actual_durations: dict[str, float],
    model_durations: dict[str, float],
    partition_count: int,
    actual_node_durations: dict[str, float] | None = None,
    split_ratio: float | None = None,
) -> tuple[float, float]:
    """Return (min_shard_seconds, max_shard_seconds) under LPT partitioning."""
    if split_ratio is not None and actual_node_durations is not None:
        total_est = sum(model_durations.get(f, 1.0) for f in file_paths)
        threshold = split_ratio * (total_est / partition_count)
        items: list[tuple[str, float, float]] = []
        for file_path in file_paths:
            file_est = model_durations.get(file_path, 1.0)
            file_actual = actual_durations.get(file_path, 0.0)
            if file_est > threshold:
                matching_actual = {
                    nodeid: dur
                    for nodeid, dur in actual_node_durations.items()
                    if nodeid.startswith(f"{file_path}::")
                }
                if matching_actual:
                    for nodeid, actual_node_dur in matching_actual.items():
                        items.append(
                            (nodeid, model_durations.get(nodeid, 1.0), actual_node_dur)
                        )
                    continue
                else:
                    pass
            else:
                pass
            items.append((file_path, file_est, file_actual))
    else:
        items = [
            (f, model_durations.get(f, 1.0), actual_durations.get(f, 0.0))
            for f in file_paths
        ]

    ordered = sorted(items, key=lambda item: (-item[1], item[0]))
    est_loads = [0.0] * partition_count
    actual_loads = [0.0] * partition_count
    for _, est_weight, actual_weight in ordered:
        bucket = min(range(partition_count), key=est_loads.__getitem__)
        est_loads[bucket] += est_weight
        actual_loads[bucket] += actual_weight
    return min(actual_loads), max(actual_loads)


def aggregate_duration_samples(
    run_samples: Sequence[tuple[int, Sequence[ShardSample]]],
    repo_root: Path,
    fallback_model: dict[str, float],
    min_file_samples: int,
    item_split_threshold_seconds: float,
    expected_partitions: int,
) -> RefreshReport:
    """Aggregate clean and fallback shard samples into a sorted duration model."""
    clean_file_values: dict[str, list[float]] = defaultdict(list)
    retried_file_values: dict[str, list[float]] = defaultdict(list)
    clean_node_values: dict[str, list[float]] = defaultdict(list)
    retried_node_values: dict[str, list[float]] = defaultdict(list)
    run_actual_files_list: list[dict[str, float]] = []
    run_actual_nodes_list: list[dict[str, float]] = []
    sampled_run_ids: list[int] = []
    clean_shard_count = 0
    retried_shard_count = 0

    for run_id, shards in run_samples:
        sampled_run_ids.append(run_id)
        run_files: dict[str, float] = defaultdict(float)
        run_nodes: dict[str, float] = defaultdict(float)
        run_file_retried: dict[str, bool] = defaultdict(bool)
        run_node_retried: dict[str, bool] = defaultdict(bool)
        for shard in shards:
            if shard.retried:
                retried_shard_count += 1
            else:
                clean_shard_count += 1
            for rel_file, elapsed in shard.file_durations.items():
                run_files[rel_file] += elapsed
                run_file_retried[rel_file] = run_file_retried[rel_file] or shard.retried
            for nodeid, elapsed in shard.node_durations.items():
                run_nodes[nodeid] += elapsed
                run_node_retried[nodeid] = run_node_retried[nodeid] or shard.retried
        for rel_file, total_elapsed in run_files.items():
            if run_file_retried[rel_file]:
                retried_file_values[rel_file].append(total_elapsed)
            else:
                clean_file_values[rel_file].append(total_elapsed)
        for nodeid, total_elapsed in run_nodes.items():
            if run_node_retried[nodeid]:
                retried_node_values[nodeid].append(total_elapsed)
            else:
                clean_node_values[nodeid].append(total_elapsed)
        run_actual_files_list.append(dict(run_files))
        run_actual_nodes_list.append(dict(run_nodes))

    all_observed_files = set(clean_file_values) | set(retried_file_values)
    fallback_files = {
        key: val
        for key, val in fallback_model.items()
        if "::" not in key and (repo_root / key).is_file()
    }
    fallback_items = {
        key: val
        for key, val in fallback_model.items()
        if "::" in key and (repo_root / key.split("::", 1)[0]).is_file()
    }

    output_files: dict[str, float] = {}
    for rel_file in sorted(all_observed_files | set(fallback_files)):
        clean_samples = clean_file_values.get(rel_file, [])
        combined_samples = (
            clean_samples
            if len(clean_samples) >= min_file_samples
            else (clean_samples + retried_file_values.get(rel_file, []))
        )
        if len(combined_samples) >= min_file_samples:
            median_seconds = max(0.001, round(statistics.median(combined_samples), 3))
            output_files[rel_file] = median_seconds
        elif rel_file in fallback_files:
            output_files[rel_file] = max(
                0.001, round(float(fallback_files[rel_file]), 3)
            )
        elif combined_samples:
            output_files[rel_file] = max(
                0.001, round(statistics.median(combined_samples), 3)
            )
        else:
            pass

    oversized_files = {
        rel_file
        for rel_file, duration in output_files.items()
        if duration >= item_split_threshold_seconds
    }
    output_items: dict[str, float] = {}
    all_observed_nodes = set(clean_node_values) | set(retried_node_values)
    for nodeid in sorted(all_observed_nodes | set(fallback_items)):
        rel_file = nodeid.split("::", 1)[0]
        if rel_file not in oversized_files:
            continue
        else:
            pass
        clean_samples = clean_node_values.get(nodeid, [])
        combined_samples = (
            clean_samples
            if len(clean_samples) >= min_file_samples
            else (clean_samples + retried_node_values.get(nodeid, []))
        )
        if len(combined_samples) >= min_file_samples:
            output_items[nodeid] = max(
                0.001, round(statistics.median(combined_samples), 3)
            )
        elif nodeid in fallback_items:
            output_items[nodeid] = max(0.001, round(float(fallback_items[nodeid]), 3))
        elif combined_samples:
            output_items[nodeid] = max(
                0.001, round(statistics.median(combined_samples), 3)
            )
        else:
            pass

    merged_model: dict[str, float] = {}
    for key in sorted({*output_files, *output_items}):
        if key in output_files:
            merged_model[key] = output_files[key]
        else:
            merged_model[key] = output_items[key]

    summary_lines = [
        "### CPU Test Duration Calibration Summary",
        "",
        f"- **Runs sampled ({len(sampled_run_ids)})**: {', '.join(str(r) for r in sampled_run_ids)}",
        f"- **Shards**: {clean_shard_count} clean, {retried_shard_count} retried",
        f"- **Model entries**: {len(output_files)} files + {len(output_items)} oversized item overrides (`>= {item_split_threshold_seconds:.0f}s`)",
        "",
        "| Top files | Updated median (s) | Previous model (s) |",
        "| --- | ---: | ---: |",
    ]
    for rel_file, dur in sorted(output_files.items(), key=lambda kv: (-kv[1], kv[0]))[
        :10
    ]:
        prev = fallback_files.get(rel_file)
        prev_text = f"{prev:.1f}" if prev is not None else "new"
        summary_lines.append(f"| `{rel_file}` | {dur:.1f} | {prev_text} |")

    if run_actual_files_list:
        latest_files = run_actual_files_list[0]
        latest_nodes = run_actual_nodes_list[0]
        file_list = sorted(latest_files)
        old_min, old_max = simulate_lpt_makespan(
            file_list, latest_files, fallback_model, expected_partitions
        )
        new_file_min, new_file_max = simulate_lpt_makespan(
            file_list, latest_files, merged_model, expected_partitions
        )
        split_min, split_max = simulate_lpt_makespan(
            file_list,
            latest_files,
            merged_model,
            expected_partitions,
            actual_node_durations=latest_nodes,
            split_ratio=0.45,
        )
        summary_lines.extend(
            [
                "",
                f"- **Latest run replay (`{sampled_run_ids[0]}`)**: "
                f"old `{old_min:.1f}..{old_max:.1f}s` -> "
                f"refreshed file `{new_file_min:.1f}..{new_file_max:.1f}s` -> "
                f"auto-split `{split_min:.1f}..{split_max:.1f}s`",
            ]
        )
    else:
        pass

    return RefreshReport(
        model=merged_model,
        sampled_run_ids=sampled_run_ids,
        clean_shard_count=clean_shard_count,
        retried_shard_count=retried_shard_count,
        file_count=len(output_files),
        item_entry_count=len(output_items),
        summary_markdown="\n".join(summary_lines) + "\n",
    )


def collect_and_refresh(
    repo: str,
    workflow: str,
    repo_root: Path,
    lookback_days: int,
    max_runs: int,
    min_runs: int,
    min_file_samples: int,
    expected_partitions: int,
    item_split_threshold_seconds: float,
    trusted_sources: str,
    fallback_model_path: Path,
    token: str,
) -> RefreshReport:
    """Fetch eligible CI runs from GitHub and build the updated duration model."""
    resolved_repo_root = repo_root.resolve()
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    pr_cache: dict[int, tuple[bool, str]] = {}
    collected_runs: list[tuple[int, list[ShardSample]]] = []

    for page in range(1, 6):
        if len(collected_runs) >= max_runs:
            break
        else:
            pass
        payload = github_api_get_json(
            f"repos/{repo}/actions/workflows/{workflow}/runs?status=success&per_page=100&page={page}",
            token,
        )
        workflow_runs = payload.get("workflow_runs") or []
        if not workflow_runs:
            break
        else:
            pass
        reached_cutoff = False
        for run in workflow_runs:
            if len(collected_runs) >= max_runs:
                break
            else:
                pass
            created_at = parse_iso_timestamp(str(run["created_at"]))
            if created_at < cutoff:
                reached_cutoff = True
                break
            else:
                pass
            if not is_trusted_run(run, repo, token, trusted_sources, pr_cache):
                continue
            else:
                pass
            run_id = int(run["id"])
            artifacts_payload = github_api_get_json(
                f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100",
                token,
            )
            partition_artifacts = select_latest_partition_artifacts(
                artifacts_payload.get("artifacts") or [], expected_partitions
            )
            if partition_artifacts is None:
                continue
            else:
                pass

            shards_by_partition: dict[int, ShardSample] = {}
            valid_run = True

            def fetch_and_parse(partition_id: int) -> tuple[int, ShardSample | None]:
                attempt, artifact_id = partition_artifacts[partition_id]
                raw_zip = download_artifact_zip_bytes(repo, artifact_id, token)
                return (
                    partition_id,
                    parse_partition_artifact_zip(
                        raw_zip, partition_id, attempt, resolved_repo_root
                    ),
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(fetch_and_parse, partition_id)
                    for partition_id in range(expected_partitions)
                ]
                for future in futures:
                    try:
                        partition_id, parsed = future.result()
                    except Exception:
                        valid_run = False
                        continue
                    if parsed is None:
                        valid_run = False
                    else:
                        shards_by_partition[partition_id] = parsed
            if valid_run and len(shards_by_partition) == expected_partitions:
                shards = [
                    shards_by_partition[partition_id]
                    for partition_id in range(expected_partitions)
                ]
                collected_runs.append((run_id, shards))
            else:
                pass
        if reached_cutoff:
            break
        else:
            pass

    if len(collected_runs) < min_runs:
        raise RuntimeError(
            f"Found only {len(collected_runs)} complete trusted runs in the last "
            f"{lookback_days} days; require at least {min_runs}."
        )
    else:
        pass

    fallback_model: dict[str, float] = {}
    if fallback_model_path.is_file():
        fallback_model = validate_duration_model(
            fallback_model_path,
            min_files=0,
            max_bytes=DEFAULT_MAX_MODEL_BYTES * 4,
            max_duration_seconds=DEFAULT_MAX_DURATION_SECONDS,
        )
    else:
        pass

    return aggregate_duration_samples(
        collected_runs,
        repo_root=resolved_repo_root,
        fallback_model=fallback_model,
        min_file_samples=min_file_samples,
        item_split_threshold_seconds=item_split_threshold_seconds,
        expected_partitions=expected_partitions,
    )


def reject_duplicate_keys_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode JSON object pairs while rejecting duplicate keys."""
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        else:
            decoded[key] = value
    return decoded


def is_valid_duration_key(key: str) -> bool:
    """Validate that a duration entry key targets a repo-relative tests/ Python file."""
    file_part = key.split("::", 1)[0]
    if not file_part.startswith("tests/") or not file_part.endswith(".py"):
        return False
    elif "\\" in key:
        return False
    else:
        pass
    path_segments = file_part.split("/")
    if any(segment in ("", ".", "..") for segment in path_segments):
        return False
    elif "::" in key and not key.split("::", 1)[1]:
        return False
    else:
        return True


def validate_duration_model(
    model_path: Path,
    min_files: int = DEFAULT_MIN_VALID_FILES,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
) -> dict[str, float]:
    """Validate duration JSON schema and bounds, raising ValueError on violations."""
    if not model_path.is_file():
        raise ValueError(f"Duration model file does not exist: {model_path}")
    else:
        pass
    raw_bytes = model_path.read_bytes()
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Duration model exceeds max size ({len(raw_bytes)} > {max_bytes} bytes)."
        )
    else:
        pass
    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys_object_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON in duration model: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Duration model top-level value must be a JSON object.")
    else:
        pass

    validated: dict[str, float] = {}
    file_key_count = 0
    for key, value in parsed.items():
        if not isinstance(key, str) or not is_valid_duration_key(key):
            raise ValueError(f"Invalid duration model key: {key!r}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid non-numeric duration for {key!r}: {value!r}")
        else:
            pass
        float_value = float(value)
        if not math.isfinite(float_value) or not (
            0.0 < float_value <= max_duration_seconds
        ):
            raise ValueError(
                f"Out-of-range duration for {key!r}: {float_value!r} "
                f"(must be in (0, {max_duration_seconds}])."
            )
        else:
            pass
        if "::" not in key:
            file_key_count += 1
        else:
            pass
        validated[key] = float_value

    if file_key_count < min_files:
        raise ValueError(
            f"Duration model contains too few file entries: {file_key_count} < {min_files}."
        )
    else:
        pass
    return validated


def compute_file_sha256(file_path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of file_path."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    refresh_parser = subparsers.add_parser(
        "refresh", help="Aggregate recent green CI JUnit XMLs into a duration model."
    )
    refresh_parser.add_argument("--repo", default=DEFAULT_REPO)
    refresh_parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    refresh_parser.add_argument("--repo-root", type=Path, default=Path("."))
    refresh_parser.add_argument(
        "--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS
    )
    refresh_parser.add_argument("--max-runs", type=int, default=DEFAULT_MAX_RUNS)
    refresh_parser.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS)
    refresh_parser.add_argument(
        "--min-file-samples", type=int, default=DEFAULT_MIN_FILE_SAMPLES
    )
    refresh_parser.add_argument(
        "--expected-partitions", type=int, default=DEFAULT_EXPECTED_PARTITIONS
    )
    refresh_parser.add_argument(
        "--item-split-threshold-seconds",
        type=float,
        default=DEFAULT_ITEM_SPLIT_THRESHOLD_SECONDS,
    )
    refresh_parser.add_argument(
        "--trusted-sources",
        choices=("main_only", "main_and_merged_pr", "all"),
        default=DEFAULT_TRUSTED_SOURCES,
    )
    refresh_parser.add_argument(
        "--fallback-model", type=Path, default=DEFAULT_FALLBACK_MODEL
    )
    refresh_parser.add_argument("--output", type=Path, required=True)
    refresh_parser.add_argument("--summary-output", type=Path, default=None)
    refresh_parser.add_argument("--token", default=None)

    validate_parser = subparsers.add_parser(
        "validate", help="Strictly validate a duration model JSON file."
    )
    validate_parser.add_argument("--model-file", type=Path, required=True)
    validate_parser.add_argument(
        "--min-files", type=int, default=DEFAULT_MIN_VALID_FILES
    )
    validate_parser.add_argument(
        "--max-bytes", type=int, default=DEFAULT_MAX_MODEL_BYTES
    )
    validate_parser.add_argument(
        "--max-duration-seconds", type=float, default=DEFAULT_MAX_DURATION_SECONDS
    )
    validate_parser.add_argument("--print-sha256", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "refresh":
        token = resolve_github_token(arguments.token)
        report = collect_and_refresh(
            repo=arguments.repo,
            workflow=arguments.workflow,
            repo_root=arguments.repo_root,
            lookback_days=arguments.lookback_days,
            max_runs=arguments.max_runs,
            min_runs=arguments.min_runs,
            min_file_samples=arguments.min_file_samples,
            expected_partitions=arguments.expected_partitions,
            item_split_threshold_seconds=arguments.item_split_threshold_seconds,
            trusted_sources=arguments.trusted_sources,
            fallback_model_path=arguments.fallback_model,
            token=token,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report.model, indent=2) + "\n", encoding="utf-8"
        )
        if arguments.summary_output is not None:
            arguments.summary_output.parent.mkdir(parents=True, exist_ok=True)
            arguments.summary_output.write_text(
                report.summary_markdown, encoding="utf-8"
            )
        else:
            pass
        print(report.summary_markdown, end="")
        return 0
    elif arguments.command == "validate":
        try:
            validate_duration_model(
                arguments.model_file,
                min_files=arguments.min_files,
                max_bytes=arguments.max_bytes,
                max_duration_seconds=arguments.max_duration_seconds,
            )
        except ValueError as exc:
            print(f"Validation failed: {exc}", file=sys.stderr)
            return 1
        if arguments.print_sha256:
            print(compute_file_sha256(arguments.model_file))
        else:
            pass
        return 0
    else:
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
