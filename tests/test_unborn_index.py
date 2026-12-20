"""An explicitly selected unborn repository can export its staged index safely."""

import asyncio
import subprocess
from pathlib import Path

from repo_snapshot.discovery import RepoCandidate
from repo_snapshot.export import export_repo, plan_export
from repo_snapshot.runner import RunRequest, snapshot_run
from repo_snapshot.sync import sync_repo

from .conftest import git


def unborn(sandbox):
    work = sandbox.projects / "unborn"
    git("init", "-b", "main", str(work), cwd=sandbox.root)
    (work / "code.py").write_text("staged = True\n")
    (work / ".env").write_text("secret=not-for-export\n")
    git("add", "code.py", ".env", cwd=work)
    (work / "code.py").write_text("working = True\n")
    (work / "scratch.txt").write_text("untracked\n")
    return work


def test_opted_in_unborn_index_is_scanned_without_changing_source(sandbox, tmp_path):
    work = unborn(sandbox)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    index = (work / ".git" / "index").read_bytes()
    objects = sorted(
        str(p.relative_to(work / ".git" / "objects"))
        for p in (work / ".git" / "objects").rglob("*")
        if p.is_file()
    )
    result = asyncio.run(export_repo(candidate, sync, cfg, tmp_path / "stage"))
    tree = tmp_path / "stage" / "snapshot" / "repos" / "unborn"
    assert result.status == "EXPORTED"
    assert "staged" in result.ref_label.lower()
    assert not result.commit_sha
    assert (tree / "code.py").read_text() == "staged = True\n"
    assert not (tree / ".env").exists()
    assert not (tree / "scratch.txt").exists()
    assert (work / "code.py").read_text() == "working = True\n"
    assert (work / ".git" / "index").read_bytes() == index
    assert (
        sorted(
            str(p.relative_to(work / ".git" / "objects"))
            for p in (work / ".git" / "objects").rglob("*")
            if p.is_file()
        )
        == objects
    )


def test_unborn_index_requires_explicit_opt_in(sandbox, tmp_path):
    work = unborn(sandbox)
    cfg = sandbox.load()
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    result = asyncio.run(export_repo(candidate, sync, cfg, tmp_path / "stage"))
    assert result.status == "FAILED"
    assert not (tmp_path / "stage" / "snapshot" / "repos" / "unborn").exists()


def test_opt_in_does_not_change_a_committed_repository_export(sandbox, tmp_path):
    work = sandbox.make_repo("unborn", {"code.py": "committed = True\n"})
    (work / "code.py").write_text("working = True\n")
    git("add", "code.py", cwd=work)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    result = asyncio.run(export_repo(candidate, sync, cfg, tmp_path / "stage"))
    assert result.status == "EXPORTED"
    assert result.commit_sha == git("rev-parse", "HEAD", cwd=work)
    assert (
        tmp_path / "stage" / "snapshot" / "repos" / "unborn" / "code.py"
    ).read_text() == "committed = True\n"


def test_unborn_dry_run_does_not_modify_index_or_git_objects(sandbox):
    work = unborn(sandbox)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    index = (work / ".git" / "index").read_bytes()
    objects = sorted(
        str(p.relative_to(work / ".git" / "objects"))
        for p in (work / ".git" / "objects").rglob("*")
        if p.is_file()
    )
    result = asyncio.run(plan_export(candidate, sync, cfg))
    assert result.status == "PLANNED"
    assert (work / ".git" / "index").read_bytes() == index
    assert (
        sorted(
            str(p.relative_to(work / ".git" / "objects"))
            for p in (work / ".git" / "objects").rglob("*")
            if p.is_file()
        )
        == objects
    )


def test_unborn_secret_finding_blocks_output(sandbox, tmp_path):
    work = unborn(sandbox)
    (work / "leak.txt").write_text("FAKE_LEAK_ABCDEFGH\n")
    git("add", "leak.txt", cwd=work)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    result = asyncio.run(
        export_repo(
            candidate, sync, cfg, tmp_path / "stage", scanner_path=str(sandbox.bin / "gitleaks")
        )
    )
    assert result.status == "BLOCKED_SECRET"
    assert not (tmp_path / "stage" / "snapshot" / "repos" / "unborn").exists()
    assert not (tmp_path / "stage" / "snapshot" / "zips" / "unborn.zip").exists()


def test_empty_or_conflicted_unborn_indexes_fail_closed(sandbox, tmp_path):
    work = unborn(sandbox)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    candidate = RepoCandidate("unborn", work, "")
    sync = asyncio.run(sync_repo(work, cfg, mode="classify"))
    entry = git("ls-files", "-s", "code.py", cwd=work).split()[1]
    git("rm", "--cached", "-f", "-r", ".", cwd=work)
    empty = asyncio.run(export_repo(candidate, sync, cfg, tmp_path / "empty"))
    assert empty.status == "FAILED"
    assert "empty" in empty.error
    subprocess.run(
        ["git", "-C", str(work), "update-index", "--index-info"],
        input=f"100644 {entry} 1\tcode.py\n",
        text=True,
        check=True,
    )
    conflict = asyncio.run(export_repo(candidate, sync, cfg, tmp_path / "conflict"))
    assert conflict.status == "FAILED"
    assert "unresolved" in conflict.error


def test_snapshot_run_discovers_and_labels_opted_in_unborn_repo(sandbox, tmp_path):
    work = unborn(sandbox)
    git("remote", "add", "origin", "https://github.com/example/unborn.git", cwd=work)
    cfg = sandbox.load('[export]\nunborn_index_repos = ["unborn"]\n')
    result = snapshot_run(
        cfg,
        RunRequest(mode="export", skip_sync=True, no_upload=True, output_dir=str(tmp_path / "out")),
    )
    assert len(result.repos) == 1
    assert result.repos[0].export_status == "EXPORTED"
    assert result.repos[0].export_ref == "staged index (uncommitted)"
    assert not result.repos[0].commit_sha
    assert result.repos[0].secret_scan_status == "CLEAN"
    manifest = (Path(result.output_dir) / "MANIFEST.md").read_text()
    assert "staged index (uncommitted)" in manifest
    assert "Unstaged and untracked" in manifest
