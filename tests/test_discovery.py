"""T-1.1: discovery includes only personal repos and excludes everything else."""

from __future__ import annotations

import hashlib
import subprocess

import pytest

from repo_snapshot._foundation import ConfigError, RunFatal
from repo_snapshot.discovery import discover_repos, normalize_remote, owner_allowed
from repo_snapshot.runner import RunRequest, snapshot_run


def test_given_mixed_projects_dir_when_discovering_then_only_personal_repos_are_included(
    sandbox,
):
    sandbox.make_repo("personal-one", owner="example")
    sandbox.make_repo("personal-two", owner="example")
    sandbox.make_repo("work-secret", owner="example")  # excluded by glob
    sandbox.make_repo("foreign", owner="other-org")  # remote owner not allowed
    sandbox.make_repo("forked", owner="other-org")  # not allowed but explicitly included
    (sandbox.projects / "alias").symlink_to(sandbox.projects / "work-secret")
    (sandbox.projects / "plain-dir").mkdir()
    cfg = sandbox.load(
        '[source]\nexclude_repos = ["work-*"]\nallowed_remote_owners = ["github.com/example/"]\n'
        'include_repos = ["forked"]\n'
    )

    found = discover_repos(cfg)

    assert [r.name for r in found.repos] == ["forked", "personal-one", "personal-two"]
    reasons = {e.name: e.reason for e in found.excluded}
    assert "exclude_repos" in reasons["work-secret"]
    assert "symlink" in reasons["alias"]
    assert "owner" in reasons["foreign"]
    assert reasons["plain-dir"] == "not a git repository"
    assert found.excluded_by_policy == 3


def test_given_excluded_directory_when_discovering_then_no_git_process_touches_it(sandbox):
    sandbox.make_repo("keep-me")
    sandbox.make_repo("work-private")
    cfg = sandbox.load('[source]\nexclude_repos = ["work-*"]\n')
    sandbox.reset_logs()

    discover_repos(cfg)

    assert sandbox.git_calls()  # the kept repo was inspected
    assert not any("work-private" in c for c in sandbox.git_calls())


def test_given_denied_remote_pattern_when_discovering_then_repo_is_excluded_even_if_included(
    sandbox,
):
    sandbox.make_repo("client-fork", owner="acme-corp")
    cfg = sandbox.load(
        '[source]\ndenied_remote_patterns = ["acme-corp"]\ninclude_repos = ["client-fork"]\n'
    )

    found = discover_repos(cfg)

    assert found.repos == []
    assert "denied_remote_patterns" in found.excluded[0].reason


def test_given_credentials_in_remote_when_discovering_then_url_is_stripped(sandbox):
    work = sandbox.make_repo("leaky")
    subprocess.run(
        [
            "git",
            "remote",
            "set-url",
            "origin",
            "https://user:pa55w0rd@github.com/example/leaky.git",
        ],
        cwd=work,
        check=True,
    )

    found = discover_repos(sandbox.load())

    assert found.repos[0].remote_url == "https://github.com/example/leaky.git"


def test_given_explicit_mode_when_discovering_then_only_included_names_are_considered(sandbox):
    sandbox.make_repo("one")
    sandbox.make_repo("two")
    cfg = sandbox.load('[source]\ndiscovery_mode = "explicit"\ninclude_repos = ["two"]\n')

    assert [r.name for r in discover_repos(cfg).repos] == ["two"]


def test_explicit_nested_gitfile_is_discovered_without_changing_the_checkout(sandbox):
    parent = sandbox.make_repo("parent")
    source = sandbox.make_repo("source")
    nested = parent / "nested"
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(nested)], check=True
    )
    cfg = sandbox.load('[source.additional_repos]\nNested = "parent/nested"\n')

    before = subprocess.check_output(["git", "-C", str(nested), "rev-parse", "HEAD"])
    result = discover_repos(cfg)
    assert [(r.name, r.path) for r in result.repos if r.name == "Nested"] == [("Nested", nested)]
    assert subprocess.check_output(["git", "-C", str(nested), "rev-parse", "HEAD"]) == before


@pytest.mark.parametrize(
    "relative", ["../outside", "/absolute/path", "parent/../outside", "parent/\\other"]
)
def test_additional_repo_rejects_escaping_paths(sandbox, relative):
    with pytest.raises(ConfigError):
        sandbox.load(f"[source.additional_repos]\nNested = {relative!r}\n")


def test_additional_repo_never_bypasses_ancestor_exclusions_or_symlinks(sandbox):
    private = sandbox.make_repo("work-private")
    source = sandbox.make_repo("source")
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(private / "nested")],
        check=True,
    )
    (sandbox.projects / "alias").symlink_to(private)
    cfg = sandbox.load(
        '[source]\nexclude_repos = ["work-*"]\n'
        '[source.additional_repos]\nDenied = "work-private/nested"\nViaLink = "alias/nested"\n'
    )
    sandbox.reset_logs()
    result = discover_repos(cfg)
    assert not {"Denied", "ViaLink"} & {r.name for r in result.repos}
    assert not any("work-private" in call for call in sandbox.git_calls())


def test_additional_repo_rejects_output_name_collisions(sandbox):
    sandbox.make_repo("parent")
    cfg = sandbox.load('[source.additional_repos]\nParent = "parent/nested"\n')
    with pytest.raises(RunFatal, match="collides"):
        discover_repos(cfg)


def test_additional_gitfile_cannot_point_into_excluded_repository(sandbox):
    parent = sandbox.make_repo("parent")
    private = sandbox.make_repo("work-private")
    nested = parent / "nested"
    nested.mkdir()
    (nested / ".git").write_text(f"gitdir: {private / '.git'}\n")
    cfg = sandbox.load(
        '[source]\nexclude_repos = ["work-*"]\n'
        '[source.additional_repos]\nNested = "parent/nested"\n'
    )
    sandbox.reset_logs()
    result = discover_repos(cfg)
    assert "Nested" not in {r.name for r in result.repos}
    assert not any(str(nested) in call for call in sandbox.git_calls())


def test_additional_repo_respects_path_exclusion_before_running_git(sandbox):
    parent = sandbox.make_repo("parent")
    source = sandbox.make_repo("source")
    nested = parent / "nested"
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(nested)], check=True
    )
    cfg = sandbox.load(
        '[source]\nexclude_repos = ["parent/nested"]\n'
        '[source.additional_repos]\nNested = "parent/nested"\n'
    )
    sandbox.reset_logs()
    assert "Nested" not in {r.name for r in discover_repos(cfg).repos}
    assert not any(str(nested) in call for call in sandbox.git_calls())


def test_additional_gitfile_cannot_use_excluded_common_directory(sandbox):
    parent = sandbox.make_repo("parent")
    private = sandbox.make_repo("work-private")
    nested = parent / "nested"
    nested.mkdir()
    local_gitdir = parent / ".git" / "worktrees" / "custom"
    local_gitdir.mkdir(parents=True)
    (local_gitdir / "commondir").write_text(str(private / ".git"))
    (nested / ".git").write_text(f"gitdir: {local_gitdir}\n")
    cfg = sandbox.load(
        '[source]\nexclude_repos = ["work-*"]\n'
        '[source.additional_repos]\nNested = "parent/nested"\n'
    )
    sandbox.reset_logs()
    result = discover_repos(cfg)
    assert "Nested" not in {r.name for r in result.repos}
    assert not any(str(nested) in call for call in sandbox.git_calls())


def test_snapshot_exports_additional_checkout_without_fetching_or_mutating_it(sandbox, tmp_path):
    parent = sandbox.make_repo("parent")
    source = sandbox.make_repo("source")
    nested = parent / "nested"
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(nested)], check=True
    )
    sandbox.commit_local("source", "local.txt", "new local default-branch content\n")
    expected = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "main"], text=True
    ).strip()
    index = source / ".git" / "worktrees" / "nested" / "index"
    before = hashlib.sha256(index.read_bytes()).digest()
    cfg = sandbox.load('[source.additional_repos]\nNested = "parent/nested"\n')
    sandbox.reset_logs()
    result = snapshot_run(
        cfg, RunRequest(mode="export", no_upload=True, output_dir=str(tmp_path / "out"))
    )
    nested_result = next(repo for repo in result.repos if repo.name == "Nested")
    assert nested_result.export_status == "EXPORTED"
    assert nested_result.commit_sha == expected
    assert "refs not refreshed" in nested_result.sync_detail
    assert (tmp_path / "out" / "snapshot" / "repos" / "Nested" / "local.txt").exists()
    assert hashlib.sha256(index.read_bytes()).digest() == before
    calls = [c for c in sandbox.git_calls() if str(nested) in c]
    assert not any({"fetch", "merge", "status"} & set(c.split()) for c in calls)


def test_additional_checkout_still_runs_secret_scanner(sandbox, tmp_path):
    parent = sandbox.make_repo("parent")
    source = sandbox.make_repo("source", {"leak.txt": "FAKE_LEAK_ABCDEFGH12\n"})
    nested = parent / "nested"
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(nested)], check=True
    )
    cfg = sandbox.load(
        '[source.additional_repos]\nNested = "parent/nested"\n'
        '[secret_scan]\non_finding = "fail_repo"\n'
    )
    result = snapshot_run(
        cfg, RunRequest(repos=["Nested"], no_upload=True, output_dir=str(tmp_path / "out"))
    )
    assert result.repos[0].export_status == "BLOCKED_SECRET"
    assert not (tmp_path / "out" / "snapshot" / "repos" / "Nested").exists()


def test_given_various_remote_url_forms_when_normalized_then_host_owner_repo():
    assert normalize_remote("git@github.com:Example/Repo.git") == "github.com/example/repo"
    assert normalize_remote("https://tok@github.com/example/repo.git/") == "github.com/example/repo"
    assert normalize_remote("ssh://git@host.example/o/r") == "host.example/o/r"
    assert owner_allowed("git@github.com:example/r.git", ["github.com/example/"])
    assert owner_allowed("https://github.com/example/r", ["example"])
    assert not owner_allowed("https://github.com/exampleish/r", ["github.com/example"])
    assert not owner_allowed("", ["example"])
    assert owner_allowed("", [])


def test_additional_checkout_does_not_silently_export_divergent_refs(sandbox, tmp_path):
    parent = sandbox.make_repo("parent")
    source = sandbox.make_repo("source")
    nested = parent / "nested"
    subprocess.run(
        ["git", "-C", str(source), "worktree", "add", "--detach", str(nested)], check=True
    )
    sandbox.commit_local("source", "local.txt", "local branch\n")
    subprocess.run(
        ["git", "-C", str(nested), "checkout", "-b", "remote-side", "origin/main"], check=True
    )
    (nested / "remote.txt").write_text("remote branch\n")
    subprocess.run(["git", "-C", str(nested), "add", "remote.txt"], check=True)
    subprocess.run(["git", "-C", str(nested), "commit", "-m", "remote branch"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "update-ref", "refs/remotes/origin/main", "remote-side"],
        check=True,
    )
    cfg = sandbox.load('[source.additional_repos]\nNested = "parent/nested"\n')
    result = snapshot_run(
        cfg, RunRequest(repos=["Nested"], no_upload=True, output_dir=str(tmp_path / "out"))
    )
    assert result.repos[0].export_status == "FAILED"
    assert "diverg" in str(result.repos[0]).lower()
    assert not (tmp_path / "out" / "snapshot" / "repos" / "Nested").exists()
