# SPDX-License-Identifier: Apache-2.0
"""Unit tests for stale PR CI home pruning on self-hosted H100 runners."""

from __future__ import annotations

import fcntl
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
PRUNE_SCRIPT_PATH = REPO_ROOT / ".github/scripts/prune_stale_pr_ci_homes.py"
OMNI_CI_WORKFLOW_PATH = REPO_ROOT / ".github/workflows/omni-ci.yaml"
OMNI_SETUP_ACTION_PATH = REPO_ROOT / ".github/actions/omni-setup/action.yaml"
DELETED_CLOSE_WORKFLOW_PATH = (
    REPO_ROOT / ".github/workflows/cleanup-pr-ci-home-on-close.yaml"
)

NOW_TIMESTAMP = 1_800_000_000.0
STALE_MTIME = NOW_TIMESTAMP - 200 * 3600.0
FRESH_MTIME = NOW_TIMESTAMP - 24 * 3600.0


def load_prune_module():
    spec = importlib.util.spec_from_file_location(
        "prune_stale_pr_ci_homes", PRUNE_SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError(f"Unable to load {PRUNE_SCRIPT_PATH}")
    else:
        pass
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PRUNE_MODULE = load_prune_module()


def make_directory_with_mtime(
    root: Path,
    name: str,
    directory_mtime: float,
    files: dict[str, float] | None = None,
) -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    if files is not None:
        for file_name, file_mtime in files.items():
            file_path = directory / file_name
            file_path.write_text("marker\n", encoding="utf-8")
            os.utime(file_path, (file_mtime, file_mtime))
    else:
        pass
    os.utime(directory, (directory_mtime, directory_mtime))
    return directory


def test_pruner_removes_only_stale_pr_homes_and_preserves_fresh_current_and_other_entries(
    tmp_path: Path,
) -> None:
    stale_home = make_directory_with_mtime(
        tmp_path,
        "pr-100",
        STALE_MTIME,
        {".omni-env-complete": STALE_MTIME, ".deps-hash": STALE_MTIME},
    )
    recently_reused_home = make_directory_with_mtime(
        tmp_path,
        "pr-101",
        STALE_MTIME,
        {".omni-env-complete": STALE_MTIME, ".last-used": FRESH_MTIME},
    )
    fresh_setup_home = make_directory_with_mtime(
        tmp_path,
        "pr-102",
        STALE_MTIME,
        {".omni-env-complete": FRESH_MTIME},
    )
    current_home = make_directory_with_mtime(tmp_path, "pr-103", STALE_MTIME)
    run_home = make_directory_with_mtime(tmp_path, "run-999", STALE_MTIME)
    cache_home = make_directory_with_mtime(tmp_path, "sglang-cache", STALE_MTIME)
    outside_target = make_directory_with_mtime(tmp_path, "outside", STALE_MTIME)
    symlink_home = tmp_path / "pr-104"
    symlink_home.symlink_to(outside_target)

    report = PRUNE_MODULE.prune_stale_pull_request_homes(
        ci_home_root=tmp_path,
        current_ci_home=current_home,
        now_timestamp=NOW_TIMESTAMP,
        max_age_hours=168.0,
    )

    assert report.removed_pull_requests == (100,)
    assert report.skipped_pull_requests == (101, 102)
    assert not stale_home.exists()
    assert recently_reused_home.exists()
    assert fresh_setup_home.exists()
    assert current_home.exists()
    assert run_home.exists()
    assert cache_home.exists()
    assert symlink_home.is_symlink()
    assert outside_target.exists()


def test_pruner_respects_held_prepare_lock_and_creates_missing_lock_atomically(
    tmp_path: Path,
) -> None:
    locked_home = make_directory_with_mtime(tmp_path, "pr-200", STALE_MTIME)
    unlocked_home = make_directory_with_mtime(tmp_path, "pr-201", STALE_MTIME)
    lock_directory = tmp_path / "uv-cache"
    lock_directory.mkdir(parents=True, exist_ok=True)
    held_lock_path = lock_directory / PRUNE_MODULE.build_prepare_lock_name(locked_home)
    unlocked_lock_path = lock_directory / PRUNE_MODULE.build_prepare_lock_name(
        unlocked_home
    )

    with held_lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            report = PRUNE_MODULE.prune_stale_pull_request_homes(
                ci_home_root=tmp_path,
                current_ci_home=None,
                now_timestamp=NOW_TIMESTAMP,
                max_age_hours=168.0,
            )
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    assert report.removed_pull_requests == (201,)
    assert report.skipped_pull_requests == (200,)
    assert locked_home.exists()
    assert not unlocked_home.exists()
    assert unlocked_lock_path.is_file()


def test_pruner_skips_removal_when_activity_refreshes_before_lock_acquired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raced_home = make_directory_with_mtime(tmp_path, "pr-205", STALE_MTIME)
    original_latest_activity = PRUNE_MODULE.latest_activity_timestamp
    call_count = 0

    def simulate_concurrent_touch(candidate_path: Path) -> float | None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            marker = candidate_path / ".last-used"
            marker.write_text("active\n", encoding="utf-8")
            os.utime(marker, (FRESH_MTIME, FRESH_MTIME))
        else:
            pass
        return original_latest_activity(candidate_path)

    monkeypatch.setattr(
        PRUNE_MODULE, "latest_activity_timestamp", simulate_concurrent_touch
    )

    report = PRUNE_MODULE.prune_stale_pull_request_homes(
        ci_home_root=tmp_path,
        current_ci_home=None,
        now_timestamp=NOW_TIMESTAMP,
        max_age_hours=168.0,
    )

    assert call_count == 2
    assert report.removed_pull_requests == ()
    assert report.skipped_pull_requests == (205,)
    assert raced_home.exists()


@pytest.mark.parametrize("symlink_target_kind", ["lock_directory", "lock_file"])
def test_pruner_refuses_symlinked_lock_directory_or_lock_file(
    tmp_path: Path,
    symlink_target_kind: str,
) -> None:
    stale_home = make_directory_with_mtime(tmp_path, "pr-300", STALE_MTIME)
    decoy_directory = tmp_path / "decoy-dir"
    decoy_directory.mkdir()
    decoy_file = tmp_path / "decoy.lock"
    decoy_file.write_text("decoy\n", encoding="utf-8")

    lock_directory = tmp_path / "uv-cache"
    if symlink_target_kind == "lock_directory":
        lock_directory.symlink_to(decoy_directory)
    else:
        lock_directory.mkdir()
        lock_path = lock_directory / PRUNE_MODULE.build_prepare_lock_name(stale_home)
        lock_path.symlink_to(decoy_file)

    report = PRUNE_MODULE.prune_stale_pull_request_homes(
        ci_home_root=tmp_path,
        current_ci_home=None,
        now_timestamp=NOW_TIMESTAMP,
        max_age_hours=168.0,
    )

    assert report.removed_pull_requests == ()
    assert report.skipped_pull_requests == (300,)
    assert stale_home.exists()
    assert decoy_file.read_text(encoding="utf-8") == "decoy\n"


def test_pruner_cli_main_refreshes_current_home_and_supports_touch_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_home = make_directory_with_mtime(tmp_path, "pr-400", STALE_MTIME)
    current_home = make_directory_with_mtime(tmp_path, "pr-401", STALE_MTIME)
    touch_target = make_directory_with_mtime(tmp_path, "pr-402", STALE_MTIME)
    symlink_marker_home = make_directory_with_mtime(tmp_path, "pr-403", STALE_MTIME)
    decoy_file = tmp_path / "decoy.txt"
    decoy_file.write_text("keep\n", encoding="utf-8")
    (symlink_marker_home / ".last-used").symlink_to(decoy_file)
    fifo_marker_home = make_directory_with_mtime(tmp_path, "pr-404", STALE_MTIME)
    os.mkfifo(fifo_marker_home / ".last-used")
    directory_marker_home = make_directory_with_mtime(tmp_path, "pr-405", STALE_MTIME)
    (directory_marker_home / ".last-used").mkdir()
    monkeypatch.setattr(PRUNE_MODULE.time, "time", lambda: NOW_TIMESTAMP)

    assert (
        PRUNE_MODULE.main(
            [
                "--root",
                str(tmp_path),
                "--current-home",
                str(touch_target),
                "--touch-only",
            ]
        )
        == 0
    )
    assert (touch_target / ".last-used").is_file()
    assert stale_home.exists()

    for unsafe_home in (symlink_marker_home, fifo_marker_home, directory_marker_home):
        assert (
            PRUNE_MODULE.main(
                [
                    "--root",
                    str(tmp_path),
                    "--current-home",
                    str(unsafe_home),
                    "--touch-only",
                ]
            )
            == 0
        )
    assert decoy_file.read_text(encoding="utf-8") == "keep\n"

    def raise_permission_error(
        ci_home_root: Path,
        current_ci_home: Path | None,
        timestamp: float | None = None,
    ) -> bool:
        raise PermissionError("read-only marker")

    monkeypatch.setattr(
        PRUNE_MODULE, "touch_pull_request_home_activity", raise_permission_error
    )
    assert (
        PRUNE_MODULE.main(
            [
                "--root",
                str(tmp_path),
                "--current-home",
                str(touch_target),
                "--touch-only",
            ]
        )
        == 0
    )
    monkeypatch.undo()
    monkeypatch.setattr(PRUNE_MODULE.time, "time", lambda: NOW_TIMESTAMP)

    exit_code = PRUNE_MODULE.main(
        [
            "--root",
            str(tmp_path),
            "--current-home",
            str(current_home),
            "--max-age-hours",
            "168",
        ]
    )

    assert exit_code == 0
    assert not stale_home.exists()
    assert current_home.exists()
    assert (current_home / ".last-used").is_file()

    # A second PR running setup on the same host must keep current_home after its trusted touch.
    follow_up_report = PRUNE_MODULE.prune_stale_pull_request_homes(
        ci_home_root=tmp_path,
        current_ci_home=touch_target,
        now_timestamp=NOW_TIMESTAMP,
        max_age_hours=168.0,
    )
    assert 401 in follow_up_report.skipped_pull_requests
    assert current_home.exists()

    with pytest.raises(ValueError, match="non-negative"):
        PRUNE_MODULE.main(["--root", str(tmp_path), "--max-age-hours", "-1"])


def test_omni_ci_and_setup_wire_trusted_pruner_and_activity_marker() -> None:
    assert not DELETED_CLOSE_WORKFLOW_PATH.exists()

    workflow = yaml.safe_load(OMNI_CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    setup_steps = workflow["jobs"]["setup"]["steps"]
    step_names = [step.get("name") for step in setup_steps]

    checkout_prune_index = step_names.index("Checkout trusted prune script")
    run_prune_index = step_names.index("Prune stale PR CI homes")
    remove_prune_index = step_names.index("Remove prune script directory")
    checkout_pr_index = step_names.index("Checkout code")
    assert (
        checkout_prune_index < run_prune_index < remove_prune_index < checkout_pr_index
    )

    checkout_prune_step = setup_steps[checkout_prune_index]
    assert checkout_prune_step.get("id") == "prune_checkout"
    assert checkout_prune_step.get("continue-on-error") is True
    assert checkout_prune_step["uses"].startswith("actions/checkout@")
    assert "@v" not in checkout_prune_step["uses"]
    assert checkout_prune_step["with"]["ref"] == "${{ github.sha }}"
    assert checkout_prune_step["with"]["persist-credentials"] is False
    assert (
        ".github/scripts/prune_stale_pr_ci_homes.py"
        in checkout_prune_step["with"]["sparse-checkout"]
    )

    run_prune_step = setup_steps[run_prune_index]
    assert (
        run_prune_step.get("if") == "${{ steps.prune_checkout.outcome == 'success' }}"
    )
    assert run_prune_step.get("continue-on-error") is True
    assert run_prune_step.get("timeout-minutes") == 5
    assert "env" not in run_prune_step
    assert "/opt/sglang/bin/python3 -I" in run_prune_step["run"]
    assert '--current-home "${OMNI_CI_HOME}"' in run_prune_step["run"]
    assert "|| true" not in run_prune_step["run"]

    remove_prune_step = setup_steps[remove_prune_index]
    assert remove_prune_step.get("if") == "${{ always() }}"
    assert "rm -rf .prune-scripts" in remove_prune_step["run"]

    setup_action = yaml.safe_load(OMNI_SETUP_ACTION_PATH.read_text(encoding="utf-8"))
    action_step_names = [step.get("name") for step in setup_action["runs"]["steps"]]
    touch_index = action_step_names.index("Touch PR CI home activity marker")
    restore_index = action_step_names.index("Restore cache")
    assert touch_index < restore_index
    touch_script = setup_action["runs"]["steps"][touch_index]["run"]
    assert (
        "/opt/sglang/bin/python3 -I .github/scripts/prune_stale_pr_ci_homes.py"
        in touch_script
    )
    assert "--touch-only" in touch_script
    assert "exec 200>" not in touch_script
