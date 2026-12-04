# SPDX-License-Identifier: Apache-2.0
"""Prune stale PR-scoped CI homes under /data/omni-ci on self-hosted runners."""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import logging
import os
import re
import shutil
import stat
import time
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

DEFAULT_MAX_AGE_HOURS = 168.0
LOCK_DIRECTORY_NAME = "uv-cache"
ACTIVITY_MARKER_NAME = ".last-used"
PR_HOME_NAME_PATTERN = re.compile(r"^pr-([0-9]+)$")


@dataclass(frozen=True, kw_only=True)
class PruneReport:
    removed_pull_requests: tuple[int, ...]
    skipped_pull_requests: tuple[int, ...]


def parse_pull_request_number(directory_name: str) -> int | None:
    match = PR_HOME_NAME_PATTERN.fullmatch(directory_name)
    if match is None:
        return None
    else:
        return int(match.group(1))


def build_prepare_lock_name(candidate_path: Path) -> str:
    digest = hashlib.sha256(str(candidate_path).encode("utf-8")).hexdigest()
    return f"omni-venv-prepare-{digest}.lock"


def latest_activity_timestamp(candidate_path: Path) -> float | None:
    """Return the newest mtime of candidate_path and its direct children, failing closed on error."""
    try:
        latest_mtime = os.lstat(candidate_path).st_mtime
        with os.scandir(candidate_path) as entries:
            for entry in entries:
                entry_mtime = entry.stat(follow_symlinks=False).st_mtime
                if entry_mtime > latest_mtime:
                    latest_mtime = entry_mtime
                else:
                    pass
    except FileNotFoundError:
        return None
    except OSError:
        return float("inf")
    return latest_mtime


def open_prepare_lock_descriptor(
    ci_home_root: Path,
    candidate_path: Path,
) -> int | None:
    """Open the shared prepare lock under ci_home_root/uv-cache without following symlinks."""
    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    file_flags = (
        os.O_CREAT
        | os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    root_descriptor: int | None = None
    lock_directory_descriptor: int | None = None
    lock_descriptor: int | None = None
    try:
        root_descriptor = os.open(ci_home_root, directory_flags)
        try:
            os.mkdir(LOCK_DIRECTORY_NAME, 0o755, dir_fd=root_descriptor)
        except FileExistsError:
            pass
        lock_directory_descriptor = os.open(
            LOCK_DIRECTORY_NAME,
            directory_flags,
            dir_fd=root_descriptor,
        )
        lock_descriptor = os.open(
            build_prepare_lock_name(candidate_path),
            file_flags,
            0o644,
            dir_fd=lock_directory_descriptor,
        )
        if not stat.S_ISREG(os.fstat(lock_descriptor).st_mode):
            LOGGER.warning(
                f"Skipping {candidate_path}: lock path is not a regular file"
            )
            os.close(lock_descriptor)
            lock_descriptor = None
            return None
        else:
            result_descriptor = lock_descriptor
            lock_descriptor = None
            return result_descriptor
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR, errno.ENXIO):
            LOGGER.warning(
                f"Skipping {candidate_path}: unsafe lock path ({error.strerror})"
            )
            return None
        else:
            raise
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
        else:
            pass
        if lock_directory_descriptor is not None:
            os.close(lock_directory_descriptor)
        else:
            pass
        if root_descriptor is not None:
            os.close(root_descriptor)
        else:
            pass


def touch_pull_request_home_activity(
    ci_home_root: Path,
    current_ci_home: Path | None,
    timestamp: float | None = None,
) -> bool:
    """Refresh current_ci_home/.last-used under the prepare lock without following symlinks."""
    if current_ci_home is None:
        return False
    elif current_ci_home.parent != ci_home_root:
        return False
    elif parse_pull_request_number(current_ci_home.name) is None:
        return False
    elif current_ci_home.is_symlink() or not current_ci_home.is_dir():
        return False
    else:
        pass

    lock_descriptor = open_prepare_lock_descriptor(ci_home_root, current_ci_home)
    if lock_descriptor is None:
        return False
    else:
        pass

    directory_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    marker_flags = (
        os.O_CREAT
        | os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    home_descriptor: int | None = None
    marker_descriptor: int | None = None
    try:
        fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
        try:
            home_descriptor = os.open(current_ci_home, directory_flags)
            marker_descriptor = os.open(
                ACTIVITY_MARKER_NAME,
                marker_flags,
                0o644,
                dir_fd=home_descriptor,
            )
            if not stat.S_ISREG(os.fstat(marker_descriptor).st_mode):
                return False
            elif timestamp is None:
                os.utime(marker_descriptor, None)
                return True
            else:
                os.utime(marker_descriptor, (timestamp, timestamp))
                return True
        except OSError as error:
            if error.errno in (
                errno.ENOENT,
                errno.ELOOP,
                errno.ENOTDIR,
                errno.EISDIR,
                errno.ENXIO,
            ):
                return False
            else:
                raise
        finally:
            if marker_descriptor is not None:
                os.close(marker_descriptor)
            else:
                pass
            if home_descriptor is not None:
                os.close(home_descriptor)
            else:
                pass
            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
    finally:
        os.close(lock_descriptor)


def remove_if_stale_and_unlocked(
    ci_home_root: Path,
    candidate_path: Path,
    cutoff_timestamp: float,
) -> bool:
    """Remove candidate_path when stale both before and after acquiring the prepare lock."""
    if candidate_path.parent != ci_home_root:
        return False
    elif candidate_path.is_symlink() or not candidate_path.is_dir():
        return False
    else:
        pass

    latest_mtime = latest_activity_timestamp(candidate_path)
    if latest_mtime is None or latest_mtime >= cutoff_timestamp:
        return False
    else:
        pass

    lock_descriptor = open_prepare_lock_descriptor(ci_home_root, candidate_path)
    if lock_descriptor is None:
        return False
    else:
        pass

    # note (0xtoward): keep zero-byte lock files in place because unlinking an active flock file allows concurrent lockers to open different inodes.
    try:
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        try:
            if candidate_path.is_symlink() or not candidate_path.is_dir():
                return False
            else:
                pass
            refreshed_mtime = latest_activity_timestamp(candidate_path)
            if refreshed_mtime is None or refreshed_mtime >= cutoff_timestamp:
                return False
            else:
                shutil.rmtree(candidate_path)
                return True
        finally:
            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
    finally:
        os.close(lock_descriptor)


def collect_candidate_directories(
    ci_home_root: Path,
    current_ci_home: Path | None,
) -> list[tuple[int, Path]]:
    resolved_current_home = (
        current_ci_home.resolve() if current_ci_home is not None else None
    )
    candidates: list[tuple[int, Path]] = []
    for entry in ci_home_root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        else:
            pass
        pull_request_number = parse_pull_request_number(entry.name)
        if pull_request_number is None:
            continue
        else:
            pass
        if (
            resolved_current_home is not None
            and entry.resolve() == resolved_current_home
        ):
            continue
        else:
            candidates.append((pull_request_number, entry))
    candidates.sort(key=lambda pair: pair[0])
    return candidates


def prune_stale_pull_request_homes(
    *,
    ci_home_root: Path,
    current_ci_home: Path | None,
    now_timestamp: float,
    max_age_hours: float = DEFAULT_MAX_AGE_HOURS,
) -> PruneReport:
    if ci_home_root.is_symlink() or not ci_home_root.is_dir():
        LOGGER.warning(f"Skipping stale PR home pruning: unavailable {ci_home_root}")
        return PruneReport(removed_pull_requests=(), skipped_pull_requests=())
    else:
        pass

    try:
        touch_pull_request_home_activity(
            ci_home_root, current_ci_home, timestamp=now_timestamp
        )
    except OSError as error:
        LOGGER.warning(
            f"Unable to refresh activity marker for {current_ci_home}: {error}"
        )

    cutoff_timestamp = now_timestamp - max_age_hours * 3600.0
    removed_pull_requests: list[int] = []
    skipped_pull_requests: list[int] = []

    for pull_request_number, candidate_path in collect_candidate_directories(
        ci_home_root, current_ci_home
    ):
        try:
            was_removed = remove_if_stale_and_unlocked(
                ci_home_root, candidate_path, cutoff_timestamp
            )
        except OSError as error:
            LOGGER.warning(f"Failed removing {candidate_path}: {error}")
            skipped_pull_requests.append(pull_request_number)
            continue

        if was_removed:
            LOGGER.info(f"Removed stale PR CI home {candidate_path}")
            removed_pull_requests.append(pull_request_number)
        else:
            skipped_pull_requests.append(pull_request_number)

    return PruneReport(
        removed_pull_requests=tuple(removed_pull_requests),
        skipped_pull_requests=tuple(skipped_pull_requests),
    )


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/data/omni-ci"),
        help="Host directory containing PR-scoped pr-<N> CI homes.",
    )
    parser.add_argument(
        "--current-home",
        default="",
        help="Active OMNI_CI_HOME directory for the current run, always preserved.",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=DEFAULT_MAX_AGE_HOURS,
        help="Minimum hours since last local activity before a PR CI home is pruned.",
    )
    parser.add_argument(
        "--touch-only",
        action="store_true",
        help="Only refresh the activity marker for --current-home without pruning.",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parsed_arguments = parse_arguments(arguments)
    if parsed_arguments.max_age_hours < 0:
        raise ValueError("max_age_hours must be non-negative")
    else:
        pass

    current_ci_home = (
        Path(parsed_arguments.current_home) if parsed_arguments.current_home else None
    )
    if parsed_arguments.touch_only:
        try:
            touch_pull_request_home_activity(parsed_arguments.root, current_ci_home)
        except OSError as error:
            LOGGER.warning(
                f"Unable to refresh activity marker for {current_ci_home}: {error}"
            )
        return 0
    else:
        pass

    report = prune_stale_pull_request_homes(
        ci_home_root=parsed_arguments.root,
        current_ci_home=current_ci_home,
        now_timestamp=time.time(),
        max_age_hours=parsed_arguments.max_age_hours,
    )
    LOGGER.info(
        f"Stale PR CI home pruning finished: "
        f"removed={len(report.removed_pull_requests)} "
        f"skipped={len(report.skipped_pull_requests)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
