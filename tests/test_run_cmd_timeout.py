import os
import sys
import time
from types import SimpleNamespace

import pytest

from repo_snapshot import _foundation, remote
from repo_snapshot._foundation import FileLock, run_cmd_sync, run_until_stalled
from repo_snapshot.remote import TransferWatch


def test_timeout_keeps_the_last_output_so_a_slow_run_can_be_diagnosed():
    code = "import sys,time; print('progress 42%', file=sys.stderr, flush=True); time.sleep(30)"
    res = run_cmd_sync([sys.executable, "-c", code], timeout=2)
    assert res.timed_out
    assert res.returncode == 124
    assert "timed out after 2" in res.err
    assert "progress 42%" in res.err


TICKS = (
    "import sys,time\n"
    "for n in range(20):\n"
    "    print('INFO  :', {sent}, 'B / 20 B, 5%, 1 B/s, ETA 1s', file=sys.stderr, flush=True)\n"
    "    time.sleep(0.1)\n"
    "print(sys.stdin.read())"
)


def test_a_command_that_keeps_sending_outlives_the_stall_limit():
    res = run_until_stalled(
        [sys.executable, "-c", TICKS.format(sent="n")],
        stall_seconds=1,
        made_progress=TransferWatch("copy"),
        input_bytes=b"names",
    )
    assert res.ok, res.err
    assert res.out.strip() == "names"


def test_a_stuck_command_is_stopped_although_it_keeps_printing_statistics():
    started = time.monotonic()
    res = run_until_stalled(
        [sys.executable, "-c", TICKS.format(sent="0")],
        stall_seconds=0.6,
        made_progress=TransferWatch("copy"),
    )
    assert res.timed_out and res.returncode == 124
    assert "no progress for 0.6s" in res.err and "0 B / 20 B" in res.err
    assert time.monotonic() - started < 1.9


@pytest.mark.parametrize(
    "lines, reports",
    [
        (["1 MiB / 9 MiB", "2 MiB / 9 MiB"], 2),
        (["1 MiB / 9 MiB", "1 MiB / 9 MiB"], 1),
        (["0 B / 0 B"], 0),
    ],
)
def test_a_transfer_is_reported_only_while_it_moves(monkeypatch, lines, reports):
    seen = []
    monkeypatch.setattr(remote, "PROGRESS_SECONDS", 0)
    monkeypatch.setattr(remote.log, "info", lambda event, **fields: seen.append(fields["sent"]))
    watch = TransferWatch("copy")
    for line in lines:
        watch(f"2026/01/01 00:00:00 INFO  :  {line}, 5%, 1 B/s, ETA 1s")
    assert len(seen) == reports


def test_a_waiting_run_names_the_holder_of_the_lock_at_every_interval(tmp_path, monkeypatch):
    seen = []
    logger = SimpleNamespace(
        info=lambda event, **fields: seen.append((event, fields["holder_pid"]))
    )
    monkeypatch.setattr(_foundation, "get_logger", lambda _name: logger)
    monkeypatch.setattr(_foundation, "PROGRESS_SECONDS", 0.5)
    path = tmp_path / "run.lock"
    with FileLock(path) as holder, FileLock(path) as waiter:
        assert holder.acquire()
        assert not waiter.acquire(1.2)
        assert len(seen) >= 2
        assert set(seen) == {("lock_waiting", os.getpid())}
        holder.release()
        seen.clear()
        assert waiter.acquire(1.2)
        assert not seen
