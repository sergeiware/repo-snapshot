"""Repository discovery: strict, fail-closed selection of the repos to snapshot."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ._foundation import RunFatal, redact_url, run_cmd_sync
from .config import SnapshotConfig, matches_any, path_glob_regex


@dataclass(frozen=True)
class RepoCandidate:
    name: str
    path: Path
    remote_url: str
    read_only: bool = False


@dataclass(frozen=True)
class ExcludedRepo:
    name: str
    reason: str
    policy: bool = True
    incomplete: bool = False


@dataclass
class DiscoveryResult:
    repos: list[RepoCandidate] = field(default_factory=list)
    excluded: list[ExcludedRepo] = field(default_factory=list)

    @property
    def excluded_by_policy(self) -> int:
        return sum(1 for e in self.excluded if e.policy)


def normalize_remote(url: str) -> str:
    """Reduce a Git remote URL to ``host/owner/repo`` (lowercase, no scheme or credentials)."""
    u = redact_url(url.strip())
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u, flags=re.IGNORECASE)
    scp = re.match(r"^(?:[^@/]+@)?([^:/]+):(?!//)(.+)$", u)
    if scp:
        u = f"{scp.group(1)}/{scp.group(2)}"
    u = re.sub(r"\.git/?$", "", u).strip("/")
    return u.lower()


def owner_allowed(url: str, allowed: list[str]) -> bool:
    if not allowed:
        return True
    norm = normalize_remote(url)
    if not norm:
        return False
    parts = norm.split("/")
    for entry in allowed:
        a = entry.strip().strip("/").lower()
        if not a:
            continue
        if norm == a or norm.startswith(a + "/"):
            return True
        if "/" not in a and len(parts) > 1 and parts[1] == a:
            return True
    return False


def remote_url_of(repo: Path, remote: str) -> str:
    res = run_cmd_sync(
        ["git", "-C", str(repo), "config", "--get", f"remote.{remote}.url"], timeout=15
    )
    return redact_url(res.out) if res.ok else ""


def _excluded_parts(parts: tuple[str, ...], exclusions: list[re.Pattern[str]]) -> bool:
    names = (*parts, *("/".join(parts[:end]) for end in range(1, len(parts) + 1)))
    return any(matches_any(exclusions, name) for name in names)


def _allowed_gitdir(root: Path, path: Path, exclusions: list[re.Pattern[str]]) -> bool:
    try:
        parts = path.resolve(strict=True).relative_to(root.resolve()).parts
    except (OSError, RuntimeError, ValueError):
        return False
    return not _excluded_parts(parts, exclusions)


def _small_file(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            data = handle.read(4097)
        if len(data) > 4096:
            return None
        return data.decode("utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _safe_additional_repo(
    root: Path, relative: str, exclusions: list[re.Pattern[str]]
) -> Path | None:
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink() or not path.is_dir():
            return None
    marker = path / ".git"
    if marker.is_symlink():
        return None
    if marker.is_dir():
        gitdir = marker
    elif marker.is_file():
        content = _small_file(marker)
        if not content or "\n" in content or not content.startswith("gitdir: "):
            return None
        gitdir = path / content.removeprefix("gitdir: ")
    else:
        return None
    if not _allowed_gitdir(root, gitdir, exclusions):
        return None
    common_file = gitdir / "commondir"
    if common_file.is_symlink():
        return None
    if common_file.exists():
        common_path = _small_file(common_file)
        if not common_path or "\n" in common_path:
            return None
        if not _allowed_gitdir(root, gitdir / common_path, exclusions):
            return None
    top = run_cmd_sync(["git", "-C", str(path), "rev-parse", "--show-toplevel"], timeout=15)
    common = run_cmd_sync(
        ["git", "-C", str(path), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        timeout=15,
    )
    if not top.ok or not common.ok:
        return None
    if Path(top.out).resolve() != path.resolve():
        return None
    if not _allowed_gitdir(root, Path(common.out), exclusions):
        return None
    return path


def discover_repos(
    cfg: SnapshotConfig, *, only: list[str] | None = None, tier: int | None = None
) -> DiscoveryResult:
    """Return the personal repos to process and every directory that was excluded and why.

    Exclusion globs and symlink checks run on the directory name alone, before any Git
    or filesystem read inside the candidate. ``include_repos`` bypasses only the remote
    owner allowlist; it never overrides an exclusion glob, a denied remote pattern or the
    symlink rule.
    """
    root = cfg.projects_dir
    if not root.is_dir():
        raise RunFatal(f"projects_dir does not exist or is not a directory: {root}")
    src = cfg.source
    exclude = [path_glob_regex(g) for g in src.exclude_repos]
    selection_exclude = [path_glob_regex(g) for g in src.exclude]
    include = set(src.include_repos)
    selection_include = set(src.include)
    priority = src.priority_order()
    unlisted = len(src.priority) + 1
    wanted = set(only) if only else None
    result = DiscoveryResult()

    entries = sorted(os.scandir(root), key=lambda e: e.name)
    names = {entry.name.casefold() for entry in entries}
    for name in src.additional_repos:
        if name.casefold() in names:
            raise RunFatal(f"additional repo name collides with an existing entry: {name}")
        names.add(name.casefold())
    candidates = [(e.name, e, None) for e in entries]
    candidates.extend((name, None, path) for name, path in sorted(src.additional_repos.items()))

    for name, entry, relative in candidates:
        if name.startswith("."):
            continue
        if relative is None:
            assert entry is not None
            is_link = entry.is_symlink()
            if not is_link and not entry.is_dir(follow_symlinks=False):
                continue
        else:
            is_link = False
        if wanted is not None and name not in wanted:
            continue
        if src.discovery_mode == "explicit" and name not in include:
            result.excluded.append(ExcludedRepo(name, "not in include_repos (explicit mode)"))
            continue
        if selection_include and name not in selection_include:
            result.excluded.append(ExcludedRepo(name, "not in source.include"))
            continue
        if matches_any(selection_exclude, name):
            result.excluded.append(ExcludedRepo(name, "matches source.exclude"))
            continue
        if src.unlisted == "skip" and name not in priority:
            result.excluded.append(ExcludedRepo(name, "unlisted in source.priority"))
            continue
        if tier is not None and priority.get(name, (unlisted, 0))[0] != tier:
            if wanted is not None:
                result.excluded.append(ExcludedRepo(name, "outside requested priority tier"))
            continue
        if matches_any(exclude, name):
            result.excluded.append(ExcludedRepo(name, "matches exclude_repos"))
            continue
        if relative is not None and _excluded_parts(
            tuple(relative.split("/")), exclude + selection_exclude
        ):
            result.excluded.append(ExcludedRepo(name, "ancestor matches an exclusion"))
            continue
        if is_link and not src.follow_symlinks:
            result.excluded.append(ExcludedRepo(name, "symlink (follow_symlinks = false)"))
            continue
        if relative is None:
            assert entry is not None
            path = Path(entry.path)
        else:
            path = _safe_additional_repo(root, relative, exclude + selection_exclude)
            if path is None:
                result.excluded.append(
                    ExcludedRepo(
                        name, "unsafe or unavailable additional repo", policy=False, incomplete=True
                    )
                )
                continue
        git_marker = path / ".git"
        if not git_marker.is_dir() and not (relative is not None and git_marker.is_file()):
            reason = "linked worktree or gitfile" if git_marker.exists() else "not a git repository"
            result.excluded.append(ExcludedRepo(name, reason, policy=git_marker.exists()))
            continue
        url = remote_url_of(path, cfg.sync.remote)
        low = url.lower()
        if any(p.lower() in low for p in src.denied_remote_patterns if p):
            result.excluded.append(ExcludedRepo(name, "remote matches denied_remote_patterns"))
            continue
        if name not in include and not owner_allowed(url, src.allowed_remote_owners):
            result.excluded.append(ExcludedRepo(name, "remote owner not in allowed_remote_owners"))
            continue
        result.repos.append(RepoCandidate(name, path, url, read_only=relative is not None))

    if wanted:
        missing = sorted(wanted - {r.name for r in result.repos})
        for name in missing:
            if not any(e.name == name for e in result.excluded):
                result.excluded.append(
                    ExcludedRepo(name, "requested repo not found", policy=False, incomplete=True)
                )
    result.repos.sort(key=lambda repo: priority.get(repo.name, (unlisted, 0)))
    return result
