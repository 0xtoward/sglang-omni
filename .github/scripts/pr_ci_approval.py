# SPDX-License-Identifier: Apache-2.0
"""Verify per-PR CI approval before running self-hosted PR jobs."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APPROVAL_LABEL = "ci-approved"
APPROVAL_CONTEXT = "ci/run-ci-approved"
SECBOT_CONTEXT = "sec-bot/ci-agent"
DEFAULT_APPROVAL_MODE = "pr"
STRICT_APPROVAL_MODE = "commit"
VALID_APPROVAL_MODES = frozenset({DEFAULT_APPROVAL_MODE, STRICT_APPROVAL_MODE})
TERMINAL_SECBOT_FAILURE_STATES = frozenset({"failure", "error"})
DEFAULT_SECBOT_WAIT_TIMEOUT_SECONDS = 300
DEFAULT_SECBOT_POLL_INTERVAL_SECONDS = 10
APPROVAL_CREATOR = "github-actions[bot]"
APPROVER_REPO_PERMISSIONS = frozenset({"write", "maintain", "admin"})
PULL_REQUEST_EVENTS = frozenset({"pull_request", "pull_request_target"})
NON_PR_AUTO_APPROVE_EVENTS = frozenset({"workflow_dispatch"})
SKIP_UNAPPROVED_STEP_NAME = "Skip unapproved PR"
PERMISSIONS_FILE_PATH = Path(".github/CI_PERMISSIONS.json")
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")


def is_pull_request_event(event_name: str | None) -> bool:
    return event_name in PULL_REQUEST_EVENTS


def is_full_commit_sha(value: object) -> bool:
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def parse_approval_mode(configured_mode: str | None) -> str:
    """Resolve CI_APPROVAL_MODE, defaulting unset to pr and unknown values to commit."""
    if configured_mode is None or not configured_mode.strip():
        return DEFAULT_APPROVAL_MODE
    else:
        pass
    normalized = configured_mode.strip().lower()
    if normalized in VALID_APPROVAL_MODES:
        return normalized
    else:
        print(
            f"Warning: unknown CI_APPROVAL_MODE {configured_mode!r}; failing closed to {STRICT_APPROVAL_MODE}."
        )
        return STRICT_APPROVAL_MODE


def parse_allowed_logins(configured_logins: str | None) -> frozenset[str]:
    if configured_logins is None:
        return frozenset()
    else:
        return frozenset(
            login.strip().lower()
            for login in configured_logins.split(",")
            if login.strip()
        )


def normalize_relay_url(raw_url: str | None) -> str:
    if raw_url is None:
        return ""
    else:
        pass
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    elif not cleaned.startswith("https://"):
        raise ValueError(f"SECBOT_RELAY_URL must start with https://, got {raw_url!r}.")
    else:
        return cleaned


def parse_wait_timeout_seconds(raw_timeout: str | None) -> int:
    if raw_timeout is None or not raw_timeout.strip():
        return DEFAULT_SECBOT_WAIT_TIMEOUT_SECONDS
    else:
        parsed = int(raw_timeout.strip())
        return max(0, parsed)


def fetch_github_oidc_token(audience: str) -> str:
    """Exchange GitHub Actions ambient OIDC credentials for a short-lived JWT."""
    request_url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "").strip()
    request_token = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "").strip()
    if not request_url or not request_token:
        raise RuntimeError(
            "ACTIONS_ID_TOKEN_REQUEST_URL and ACTIONS_ID_TOKEN_REQUEST_TOKEN must be set "
            "(ensure preflight job grants id-token: write)."
        )
    else:
        pass
    separator = "&" if "?" in request_url else "?"
    token_url = (
        f"{request_url}{separator}audience={urllib.parse.quote(audience, safe='')}"
    )
    request = urllib.request.Request(
        token_url,
        headers={
            "Authorization": f"Bearer {request_token}",
            "Accept": "application/json",
            "User-Agent": "sglang-omni-ci-approval/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload: object = json.load(response)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("value"), str):
        raise RuntimeError("GitHub OIDC endpoint did not return a JWT value.")
    else:
        return payload["value"]


def fetch_relay_verdict_state(
    relay_url: str,
    repository: str,
    pull_number: int,
    base_sha: str,
    head_sha: str,
    *,
    oidc_token: str,
) -> str | None:
    """Query the OIDC verdict relay pinned to repo, PR number, base SHA, and head SHA."""
    if not is_full_commit_sha(base_sha) or not is_full_commit_sha(head_sha):
        return "error"
    else:
        pass
    query = urllib.parse.urlencode(
        {
            "repo": repository,
            "pr_number": str(pull_number),
            "base_sha": base_sha.lower(),
            "head_sha": head_sha.lower(),
        }
    )
    endpoint = f"{relay_url}/v1/verdicts?{query}"
    request = urllib.request.Request(
        endpoint,
        headers={
            "Authorization": f"Bearer {oidc_token}",
            "Accept": "application/json",
            "User-Agent": "sglang-omni-ci-approval/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload: object = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            detail = ""
            try:
                detail = error.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            print(
                f"OIDC relay rejected authentication/authorization (HTTP {error.code}): {detail}",
                file=sys.stderr,
            )
            return "error"
        else:
            print(
                f"OIDC relay transient HTTP {error.code}; will retry.", file=sys.stderr
            )
            return None
    except Exception as error:
        print(f"OIDC relay request error ({error}); will retry.", file=sys.stderr)
        return None
    if not isinstance(payload, Mapping) or payload.get("found") is not True:
        return None
    else:
        pass
    returned_pr = payload.get("pr_number")
    returned_base = payload.get("base_sha")
    returned_head = payload.get("head_sha")
    returned_state = payload.get("state")
    if (
        returned_pr != pull_number
        or not isinstance(returned_base, str)
        or returned_base.lower() != base_sha.lower()
        or not isinstance(returned_head, str)
        or returned_head.lower() != head_sha.lower()
        or not isinstance(returned_state, str)
    ):
        return "error"
    else:
        normalized = returned_state.lower()
        if normalized in ("success", "failure", "error"):
            return normalized
        else:
            return None


def resolve_secbot_state(
    token: str,
    repository: str,
    pull_number: int,
    base_sha: str,
    head_sha: str,
    *,
    relay_url: str,
    secbot_logins: frozenset[str],
    statuses: list[Mapping[str, object]] | None = None,
    oidc_token: str | None = None,
) -> tuple[str | None, str]:
    """Read authoritative Sec-Bot state from the OIDC relay when configured, else commit status."""
    if relay_url:
        active_token = (
            oidc_token if oidc_token is not None else fetch_github_oidc_token(relay_url)
        )
        state = fetch_relay_verdict_state(
            relay_url,
            repository,
            pull_number,
            base_sha,
            head_sha,
            oidc_token=active_token,
        )
        return state, "OIDC relay"
    else:
        active_statuses = (
            statuses
            if statuses is not None
            else fetch_commit_statuses(token, repository, head_sha)
        )
        state = latest_trusted_status_state(
            active_statuses,
            context=SECBOT_CONTEXT,
            allowed_creators=secbot_logins,
        )
        return state, SECBOT_CONTEXT


def user_can_approve(
    collaborator_permission: str | None,
    permissions_entry: Mapping[str, object] | None,
) -> bool:
    if collaborator_permission in APPROVER_REPO_PERMISSIONS:
        return True
    elif permissions_entry is not None:
        return bool(permissions_entry.get("can_tag_run_ci_label", False))
    else:
        return False


def append_github_outputs(output_path: Path, values: Mapping[str, str]) -> None:
    with output_path.open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def github_api_json(
    token: str,
    repository: str,
    path: str,
    query: dict[str, str] | None = None,
) -> object:
    url = f"https://api.github.com/repos/{repository}{path}"
    if query is not None:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    else:
        pass
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_collaborator_permission(
    token: str, repository: str, username: str
) -> str | None:
    quoted_user = urllib.parse.quote(username, safe="")
    try:
        response = github_api_json(
            token, repository, f"/collaborators/{quoted_user}/permission"
        )
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            return None
        else:
            raise
    if isinstance(response, Mapping):
        permission = response.get("permission")
        if isinstance(permission, str):
            return permission
        else:
            return None
    else:
        return None


def fetch_commit_statuses(
    token: str, repository: str, commit_sha: str
) -> list[Mapping[str, object]]:
    """Fetch paginated commit statuses in newest-first GitHub API order."""
    statuses: list[Mapping[str, object]] = []
    page = 1
    while True:
        payload = github_api_json(
            token,
            repository,
            f"/commits/{commit_sha}/statuses",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(payload, list):
            raise RuntimeError(f"Expected commit statuses for {commit_sha[:12]}.")
        else:
            pass
        statuses.extend(item for item in payload if isinstance(item, Mapping))
        if len(payload) < 100:
            break
        else:
            page += 1
    return statuses


def latest_trusted_status_state(
    statuses: list[Mapping[str, object]],
    *,
    context: str,
    allowed_creators: frozenset[str],
) -> str | None:
    if not allowed_creators:
        return None
    else:
        pass
    target_context = context.lower()
    for status in statuses:
        status_context = status.get("context")
        creator = status.get("creator")
        creator_login = creator.get("login") if isinstance(creator, Mapping) else None
        state = status.get("state")
        if (
            isinstance(status_context, str)
            and status_context.lower() == target_context
            and isinstance(creator_login, str)
            and creator_login.lower() in allowed_creators
            and isinstance(state, str)
        ):
            return state.lower()
        else:
            pass
    return None


def has_authorized_approval_label(
    token: str, repository: str, pull_number: int, head_sha: str
) -> bool:
    """Require a live approval label from an authorized actor on the current PR head."""
    pull_request = github_api_json(token, repository, f"/pulls/{pull_number}")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError(f"Expected PR metadata for #{pull_number}.")
    else:
        pass
    head = pull_request.get("head")
    labels = pull_request.get("labels")
    if (
        pull_request.get("state") != "open"
        or not isinstance(head, Mapping)
        or head.get("sha") != head_sha
        or not isinstance(labels, list)
        or not any(
            isinstance(label, Mapping) and label.get("name") == APPROVAL_LABEL
            for label in labels
        )
    ):
        return False
    else:
        pass

    actor_login: str | None = None
    page = 1
    while True:
        events = github_api_json(
            token,
            repository,
            f"/issues/{pull_number}/events",
            {"per_page": "100", "page": str(page)},
        )
        if not isinstance(events, list):
            raise RuntimeError(f"Expected issue events for #{pull_number}.")
        else:
            pass
        for event in events:
            if not isinstance(event, Mapping):
                continue
            else:
                pass
            label = event.get("label")
            if not isinstance(label, Mapping) or label.get("name") != APPROVAL_LABEL:
                continue
            elif event.get("event") == "unlabeled":
                actor_login = None
            elif event.get("event") == "labeled":
                actor = event.get("actor")
                login = actor.get("login") if isinstance(actor, Mapping) else None
                actor_login = login if isinstance(login, str) else None
            else:
                pass
        if len(events) < 100:
            break
        else:
            page += 1
    if not actor_login:
        return False
    elif actor_login == APPROVAL_CREATOR:
        return True
    else:
        return check_login_can_approve(token, repository, actor_login)


def has_mode_approval(
    token: str,
    repository: str,
    pull_number: int,
    head_sha: str,
    *,
    approval_mode: str,
    secbot_logins: frozenset[str],
    base_sha: str = "",
    relay_url: str = "",
    wait_timeout_seconds: int = 0,
    poll_interval_seconds: int = DEFAULT_SECBOT_POLL_INTERVAL_SECONDS,
) -> tuple[bool, str]:
    """Evaluate PR authorization under pr (label) or commit (label plus sec-bot) mode."""
    if approval_mode == DEFAULT_APPROVAL_MODE:
        label_approved = has_authorized_approval_label(
            token, repository, pull_number, head_sha
        )
        return (
            label_approved,
            f"mode=pr: authorized {APPROVAL_LABEL} label on current PR head: {label_approved}",
        )
    else:
        pass

    if not has_authorized_approval_label(token, repository, pull_number, head_sha):
        return False, f"mode=commit: PR lacks authorized {APPROVAL_LABEL} label"
    else:
        pass

    trusted_human_creators = frozenset({APPROVAL_CREATOR.lower()})
    statuses = fetch_commit_statuses(token, repository, head_sha)
    if (
        latest_trusted_status_state(
            statuses,
            context=APPROVAL_CONTEXT,
            allowed_creators=trusted_human_creators,
        )
        == "success"
    ):
        return True, f"mode=commit: commit carries human {APPROVAL_CONTEXT} override"
    else:
        pass

    clean_relay_url = normalize_relay_url(relay_url)
    oidc_token: str | None = None
    if clean_relay_url:
        try:
            oidc_token = fetch_github_oidc_token(clean_relay_url)
        except Exception as error:
            return (
                False,
                f"mode=commit: OIDC token acquisition failed ({error}); requires /approve-ci {head_sha[:12]} --force",
            )
    else:
        pass

    secbot_state, source_label = resolve_secbot_state(
        token,
        repository,
        pull_number,
        base_sha,
        head_sha,
        relay_url=clean_relay_url,
        secbot_logins=secbot_logins,
        statuses=statuses,
        oidc_token=oidc_token,
    )
    if secbot_state == "success":
        return True, f"mode=commit: {APPROVAL_LABEL} label + {source_label} success"
    elif secbot_state in TERMINAL_SECBOT_FAILURE_STATES:
        return (
            False,
            f"mode=commit: {source_label} reported {secbot_state}; requires /approve-ci {head_sha[:12]} --force",
        )
    elif (not clean_relay_url and not secbot_logins) or wait_timeout_seconds <= 0:
        return (
            False,
            f"mode=commit: missing {source_label} success or {APPROVAL_CONTEXT} override",
        )
    else:
        pass

    deadline = time.monotonic() + wait_timeout_seconds
    interval = max(1, poll_interval_seconds)
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        else:
            pass
        time.sleep(min(interval, remaining))
        if not has_authorized_approval_label(token, repository, pull_number, head_sha):
            return (
                False,
                f"mode=commit: PR closed, head moved, or {APPROVAL_LABEL} removed while polling",
            )
        else:
            pass
        statuses = fetch_commit_statuses(token, repository, head_sha)
        if (
            latest_trusted_status_state(
                statuses,
                context=APPROVAL_CONTEXT,
                allowed_creators=trusted_human_creators,
            )
            == "success"
        ):
            return (
                True,
                f"mode=commit: commit received human {APPROVAL_CONTEXT} override",
            )
        else:
            pass
        secbot_state, source_label = resolve_secbot_state(
            token,
            repository,
            pull_number,
            base_sha,
            head_sha,
            relay_url=clean_relay_url,
            secbot_logins=secbot_logins,
            statuses=statuses,
            oidc_token=oidc_token,
        )
        if secbot_state == "success":
            return (
                True,
                f"mode=commit: {APPROVAL_LABEL} label + {source_label} success",
            )
        elif secbot_state in TERMINAL_SECBOT_FAILURE_STATES:
            return (
                False,
                f"mode=commit: {source_label} reported {secbot_state}; requires /approve-ci {head_sha[:12]} --force",
            )
        else:
            pass

    return (
        False,
        f"mode=commit: timed out waiting for {source_label} verdict; inspect PR or run /approve-ci {head_sha[:12]} --force",
    )


def load_event_payload() -> Mapping[str, object]:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise RuntimeError("GITHUB_EVENT_PATH is not set.")
    else:
        pass
    payload: object = json.loads(Path(event_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RuntimeError("GITHUB_EVENT_PATH must contain a JSON object.")
    else:
        pass
    return payload


@dataclass(frozen=True, kw_only=True)
class PullRequestEventMetadata:
    pull_number: int
    head_sha: str
    base_sha: str
    author_login: str
    head_repo_full_name: str | None


def extract_pull_request_metadata(
    event_payload: Mapping[str, object],
) -> PullRequestEventMetadata:
    pull_request = event_payload.get("pull_request")
    if not isinstance(pull_request, Mapping):
        raise RuntimeError("Event payload does not contain pull_request.")
    else:
        pass
    number = pull_request.get("number")
    head = pull_request.get("head")
    base = pull_request.get("base")
    user = pull_request.get("user")
    if (
        not isinstance(number, int)
        or not isinstance(head, Mapping)
        or not isinstance(user, Mapping)
    ):
        raise RuntimeError("PR payload is missing number, head, or user.")
    else:
        pass
    head_sha = head.get("sha")
    author_login = user.get("login")
    if not is_full_commit_sha(head_sha) or not isinstance(author_login, str):
        raise RuntimeError("PR payload has invalid head.sha or user.login.")
    else:
        pass
    assert isinstance(head_sha, str)
    raw_base_sha = base.get("sha") if isinstance(base, Mapping) else None
    base_sha = raw_base_sha if is_full_commit_sha(raw_base_sha) else ""
    assert isinstance(base_sha, str)
    head_repo = head.get("repo")
    head_repo_full_name: str | None = None
    if isinstance(head_repo, Mapping):
        raw_full_name = head_repo.get("full_name")
        if isinstance(raw_full_name, str):
            head_repo_full_name = raw_full_name
        else:
            pass
    else:
        pass
    return PullRequestEventMetadata(
        pull_number=number,
        head_sha=head_sha,
        base_sha=base_sha,
        author_login=author_login,
        head_repo_full_name=head_repo_full_name,
    )


def can_auto_approve_source(
    repository: str,
    head_repo_full_name: str | None,
    author_can_approve: bool,
) -> bool:
    return author_can_approve and head_repo_full_name == repository


def check_login_can_approve(token: str, repository: str, username: str) -> bool:
    collaborator_permission = fetch_collaborator_permission(token, repository, username)
    if collaborator_permission in APPROVER_REPO_PERMISSIONS:
        return True
    else:
        pass
    # note (fengxiaohu): reruns must observe permission revocations on the default branch.
    try:
        payload = github_api_json(
            token, repository, f"/contents/{PERMISSIONS_FILE_PATH.as_posix()}"
        )
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        else:
            raise
    if (
        not isinstance(payload, Mapping)
        or payload.get("encoding") != "base64"
        or not isinstance(payload.get("content"), str)
    ):
        raise RuntimeError(f"Expected base64 content for {PERMISSIONS_FILE_PATH}.")
    else:
        pass
    permissions: object = json.loads(base64.b64decode(payload["content"]))
    if not isinstance(permissions, Mapping):
        raise RuntimeError(f"Expected permissions mapping for {PERMISSIONS_FILE_PATH}.")
    else:
        entry = permissions.get(username)
        return user_can_approve(
            collaborator_permission, entry if isinstance(entry, Mapping) else None
        )


def run_check_approval(output_path: Path) -> int:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    if not is_pull_request_event(event_name):
        commit_sha = os.environ.get("GITHUB_SHA", "")
        if event_name in NON_PR_AUTO_APPROVE_EVENTS:
            append_github_outputs(
                output_path, {"approved": "true", "head_sha": commit_sha}
            )
            print(f"{event_name} event is pre-approved ({commit_sha}).")
        else:
            append_github_outputs(
                output_path, {"approved": "false", "head_sha": commit_sha}
            )
            print(f"Unsupported event {event_name or '<empty>'} is not approved.")
        return 0
    else:
        pass

    event_payload = load_event_payload()
    metadata = extract_pull_request_metadata(event_payload)

    if event_name == "pull_request":
        # note (0xtoward): all self-hosted PR workflows now trigger on pull_request_target; fail closed if pull_request still runs.
        append_github_outputs(
            output_path, {"approved": "false", "head_sha": metadata.head_sha}
        )
        print(
            f"pull_request event for PR #{metadata.pull_number} "
            f"({metadata.head_sha[:12]}) is not approved; use pull_request_target."
        )
        return 0
    else:
        pass

    token = os.environ.get("GITHUB_TOKEN", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not token or not repository:
        raise RuntimeError("GITHUB_TOKEN and GITHUB_REPOSITORY must be set.")
    else:
        pass

    author_can_approve = check_login_can_approve(
        token, repository, metadata.author_login
    )
    if can_auto_approve_source(
        repository=repository,
        head_repo_full_name=metadata.head_repo_full_name,
        author_can_approve=author_can_approve,
    ):
        is_approved = True
        reason = f"same-repo PR owned by {metadata.author_login}"
    else:
        approval_mode = parse_approval_mode(os.environ.get("CI_APPROVAL_MODE"))
        secbot_logins = parse_allowed_logins(os.environ.get("SECBOT_AGENT_LOGINS"))
        relay_url = normalize_relay_url(os.environ.get("SECBOT_RELAY_URL"))
        wait_timeout = parse_wait_timeout_seconds(
            os.environ.get("SECBOT_WAIT_TIMEOUT_SECONDS")
        )
        is_approved, reason = has_mode_approval(
            token,
            repository,
            metadata.pull_number,
            metadata.head_sha,
            approval_mode=approval_mode,
            secbot_logins=secbot_logins,
            base_sha=metadata.base_sha,
            relay_url=relay_url,
            wait_timeout_seconds=wait_timeout,
        )

    single_line_reason = " ".join(reason.splitlines()).strip()
    append_github_outputs(
        output_path,
        {
            "approved": "true" if is_approved else "false",
            "head_sha": metadata.head_sha,
            "reason": single_line_reason,
        },
    )
    print(
        f"PR #{metadata.pull_number} approval check: "
        f"approved={is_approved} ({reason})."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check-approval",
        help="Check whether the PR is approved for self-hosted CI.",
    )
    check_parser.add_argument("--github-output", type=Path, required=True)

    arguments = parser.parse_args()
    return run_check_approval(arguments.github_output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"PR CI approval failed: {error}", file=sys.stderr)
        raise SystemExit(1)
