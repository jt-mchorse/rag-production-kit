"""Descriptor aliases are opened as given, and the pre-flight refuses a socket (#444).

Two targets #439 left wrong.

A. ``--out /dev/stdout > file``. A path that names an open descriptor
(``/dev/stdout``, ``/dev/fd/N``, ``/proc/self/fd/N``, or a link to one) was
resolved before the writer decided how to write it, and the resolve erases
what it was. On macOS ``/dev/fd/1`` then looks like a regular file, the temp
file is attempted inside ``/dev/fd``, and the write fails naming
``/dev/fd/.1.<hex>.tmp``. On Linux the resolve returns the redirect target's
real path, so the file is replaced by rename and the descriptor the caller
still holds points at an unlinked file. `Path.write_text` opens the name it
was given, and so does the writer now.

B. `check_writable` returned for a Unix socket that `atomic_write_text` then
could not open, so `evals.run_eval` replaced two suite files before failing
on the third.

What these tests assert is chosen to hold on Linux and macOS alike, because
the two disagree about what opening a descriptor alias does (Linux opens the
file afresh; macOS duplicates the descriptor). No expected value is one
platform's answer:

- a redirected file is the SAME inode afterwards and holds the text;
- for an appended file, the bytes equal what `Path.write_text` leaves there;
- for each kind of descriptor, `check_writable`, `atomic_write_text` and
  `Path.write_text` succeed together or raise the same error together.

Every case that touches a descriptor runs in a child process with a timeout,
so pytest's own capture of fd 1 and 2 is not involved and nothing can hang
the suite. The socket cases run the call on a daemon thread joined with a
timeout.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from evals import run_eval
from rag_kit import io_utils as io_mod
from rag_kit.io_utils import atomic_write_text, check_writable

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors and sockets")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TIMEOUT_S = 10.0
_CHILD_TIMEOUT_S = 60
_TEXT = "café ✓\nsecond line\n"

needs_unix_sockets = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX"), reason="no Unix domain sockets"
)
not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses permission bits",
)

# The child pre-flights the target, then writes it. `sys.argv[1]` is the
# target, `sys.argv[2]` the writer to use.
_WRITE_CHILD = """
import sys
from pathlib import Path
from rag_kit.io_utils import atomic_write_text, check_writable
target, writer = sys.argv[1], sys.argv[2]
text = "caf\\u00e9 \\u2713\\nsecond line\\n"
if writer == "atomic":
    check_writable(target)
    atomic_write_text(target, text)
else:
    Path(target).write_text(text, encoding="utf-8")
"""


def _child(
    target: str, *, writer: str = "atomic", **kwargs: Any
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", _WRITE_CHILD, target, writer],
        cwd=str(_REPO_ROOT),
        check=False,
        timeout=_CHILD_TIMEOUT_S,
        **kwargs,
    )


def _run_with_timeout(fn: Callable[[], None]) -> None:
    """Run *fn* on a daemon thread; fail instead of hanging, re-raise its error."""
    errors: list[BaseException] = []

    def body() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - handed back to the test
            errors.append(exc)

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(_TIMEOUT_S)
    assert not thread.is_alive(), "the call blocked"
    if errors:
        raise errors[0]


# -- A: a descriptor alias is opened as given ----------------------------------


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_std_stream_redirected_to_a_file_is_written_into_that_file(
    tmp_path: Path, stream: str
) -> None:
    # The issue's case: `--out /dev/stdout > file`. The file the caller opened
    # must be the file that holds the text afterwards: same inode, so not
    # replaced by a rename, and nothing created beside it.
    out = tmp_path / "out.txt"
    other = subprocess.PIPE
    with open(out, "wb") as handle:
        inode = os.fstat(handle.fileno()).st_ino
        if stream == "stdout":
            proc = _child("/dev/stdout", stdout=handle, stderr=other)
            diagnostics = proc.stderr
        else:
            proc = _child("/dev/stderr", stdout=other, stderr=handle)
            diagnostics = proc.stdout + out.read_bytes()
    assert proc.returncode == 0, diagnostics.decode(errors="replace")
    assert out.read_bytes() == _TEXT.encode()
    assert os.stat(out).st_ino == inode
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.txt"]


def test_stdout_appended_to_a_file_leaves_what_write_text_leaves(tmp_path: Path) -> None:
    # `>> file` with a line already in it. Linux and macOS differ on whether
    # that line survives, and so does `Path.write_text`; the helper must leave
    # the same bytes as `Path.write_text` does, in the same file.
    results: dict[str, bytes] = {}
    for writer in ("atomic", "plain"):
        out = tmp_path / f"{writer}.txt"
        out.write_bytes(b"first line\n")
        with open(out, "ab") as handle:
            inode = os.fstat(handle.fileno()).st_ino
            proc = _child("/dev/stdout", writer=writer, stdout=handle, stderr=subprocess.PIPE)
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")
        assert os.stat(out).st_ino == inode
        results[writer] = out.read_bytes()
    assert results["atomic"] == results["plain"]
    assert results["atomic"].endswith(_TEXT.encode())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["atomic.txt", "plain.txt"]


def test_stdout_piped_delivers_the_text_to_the_reader() -> None:
    # On Linux a piped `/dev/stdout` resolves to a `pipe:[N]` name that is not
    # a path. On macOS this case already worked before #444.
    proc = _child("/dev/stdout", stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout == _TEXT.encode()


def test_dev_fd_n_on_a_regular_file_is_written_into_that_file(tmp_path: Path) -> None:
    # Before: `check_writable('/dev/fd/N')` raised `PermissionError` naming
    # `/dev/fd` on macOS.
    out = tmp_path / "out.txt"
    with open(out, "wb") as handle:
        fd = handle.fileno()
        inode = os.fstat(fd).st_ino
        proc = _child(f"/dev/fd/{fd}", pass_fds=(fd,), capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert out.read_bytes() == _TEXT.encode()
    assert os.stat(out).st_ino == inode
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.txt"]


def test_symlink_to_dev_stdout_is_written_through_and_stays_a_link(tmp_path: Path) -> None:
    # The alias is looked for along the whole link chain, not only in the
    # path as typed: `out.json -> hop -> /dev/stdout`.
    out = tmp_path / "out.txt"
    hop = tmp_path / "hop"
    hop.symlink_to("/dev/stdout")
    link = tmp_path / "out.json"
    link.symlink_to(hop)
    with open(out, "wb") as handle:
        inode = os.fstat(handle.fileno()).st_ino
        proc = _child(str(link), stdout=handle, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert out.read_bytes() == _TEXT.encode()
    assert os.stat(out).st_ino == inode
    assert link.is_symlink()
    assert hop.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["hop", "out.json", "out.txt"]


def test_bench_streaming_out_dev_stdout_redirected_exits_0(tmp_path: Path) -> None:
    # The command from the issue. Only the exit code, the absence of the error
    # line and the file's identity are asserted: the script also prints its
    # table to stdout, and how the two interleave in the file is the
    # platform's answer.
    out = tmp_path / "bench.out"
    with open(out, "wb") as handle:
        inode = os.fstat(handle.fileno()).st_ino
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.bench_streaming", "--n", "3", "--out", "/dev/stdout"],
            cwd=str(_REPO_ROOT),
            check=False,
            stdout=handle,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert b"::error::" not in proc.stderr
    assert out.stat().st_size > 0
    assert os.stat(out).st_ino == inode
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bench.out"]


# The child opens one descriptor of the named kind, then asks the pre-flight,
# the writer and `Path.write_text` about `/dev/fd/N` in that order, and prints
# what each did as JSON.
_AGREEMENT_CHILD = """
import json, os, socket, sys, tempfile
from pathlib import Path
from rag_kit.io_utils import atomic_write_text, check_writable
kind, scratch = sys.argv[1], Path(sys.argv[2])
regular = scratch / "regular.txt"
regular.write_text("", encoding="utf-8")
keep = []
if kind == "write_only_file":
    fd = os.open(regular, os.O_WRONLY)
elif kind == "read_only_file":
    fd = os.open(regular, os.O_RDONLY)
elif kind == "directory":
    fd = os.open(scratch, os.O_RDONLY)
elif kind == "closed":
    fd = os.open(regular, os.O_RDONLY)
    os.close(fd)
elif kind == "pipe_write_end":
    read_end, fd = os.pipe()
    keep.append(read_end)
elif kind == "socket":
    ours, theirs = socket.socketpair()
    keep.extend([ours, theirs])
    fd = ours.fileno()
else:
    raise SystemExit(f"unknown kind {kind}")
target = f"/dev/fd/{fd}"
outcome = {}
for name, call in (
    ("check_writable", lambda: check_writable(target)),
    ("atomic_write_text", lambda: atomic_write_text(target, "x\\n")),
    ("write_text", lambda: Path(target).write_text("x\\n", encoding="utf-8")),
):
    try:
        call()
        outcome[name] = "ok"
    except OSError as exc:
        outcome[name] = f"{type(exc).__name__} errno={exc.errno}"
outcome["created"] = sorted(p.name for p in scratch.iterdir())
print(json.dumps(outcome))
"""


@pytest.mark.parametrize(
    "kind",
    ["write_only_file", "read_only_file", "directory", "closed", "pipe_write_end", "socket"],
)
def test_preflight_writer_and_write_text_agree_on_a_dev_fd_path(tmp_path: Path, kind: str) -> None:
    # What each kind of descriptor does differs by platform (a read-only
    # descriptor on a writable file is refused on macOS and reopened for
    # writing on Linux; a socket descriptor is written on macOS and refused on
    # Linux). The contract is the same everywhere: the pre-flight predicts the
    # writer, and the writer does what `Path.write_text` does.
    proc = subprocess.run(
        [sys.executable, "-c", _AGREEMENT_CHILD, kind, str(tmp_path)],
        cwd=str(_REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr
    outcome = json.loads(proc.stdout)
    assert outcome["atomic_write_text"] == outcome["write_text"], outcome
    assert outcome["check_writable"] == outcome["atomic_write_text"], outcome
    # No temp file, and no regular file standing in for the descriptor.
    assert outcome["created"] == ["regular.txt"], outcome


def test_descriptor_alias_names_and_the_paths_that_are_not_one(tmp_path: Path) -> None:
    # Looked up on the module so that this file still collects, and its other
    # tests still run, against a tree without the predicate.
    is_alias = io_mod._is_descriptor_alias
    for name in (
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/fd/1",
        "/dev/fd/250",
        "/proc/self/fd/1",
        "/proc/thread-self/fd/1",
        "/proc/4242/fd/7",
        "/proc/4242/task/4243/fd/7",
    ):
        assert is_alias(Path(name)), name
    link = tmp_path / "link"
    link.symlink_to("/dev/stderr")
    second = tmp_path / "second"
    second.symlink_to(link)
    assert is_alias(link)
    assert is_alias(second)

    regular = tmp_path / "stdout"
    regular.write_text("", encoding="utf-8")
    to_regular = tmp_path / "to_regular"
    to_regular.symlink_to(regular)
    to_null = tmp_path / "to_null"
    to_null.symlink_to(os.devnull)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for path in (
        regular,
        to_regular,
        to_null,
        tmp_path / "missing",
        tmp_path,
        loop_a,
        Path(os.devnull),
        Path("/dev/fd"),
        Path("/dev/fd/x"),
        Path("/dev/stdout.json"),
        Path("/proc/self/fd"),
        Path("/proc/self/status"),
        Path("/tmp/dev/stdout"),
    ):
        assert not is_alias(path), str(path)


# -- B: the pre-flight refuses a socket ----------------------------------------


def _bind(directory: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> socket.socket:
    """Bind a Unix socket at *directory*/*name*.

    By relative name, because a socket path is limited to about 100 bytes and
    tmp_path can be longer.
    """
    monkeypatch.chdir(directory)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(name)
    except BaseException:
        server.close()
        raise
    return server


def _refusal(call: Callable[[], None]) -> OSError:
    """The `OSError` *call* raises; the test fails if it returns or blocks."""
    try:
        _run_with_timeout(call)
    except OSError as exc:
        return exc
    pytest.fail("the call returned instead of raising an OSError")


def _writer_error(target: Path) -> OSError:
    return _refusal(lambda: atomic_write_text(target, "data\n"))


@needs_unix_sockets
def test_check_writable_refuses_a_bound_socket_with_the_writers_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _bind(tmp_path, "sock", monkeypatch)
    try:
        target = tmp_path / "sock"
        written = _writer_error(target)
        refused = _refusal(lambda: check_writable(target))
        assert type(refused) is type(written)
        assert refused.errno == written.errno
        assert refused.filename == str(target)
        assert stat.S_ISSOCK(os.lstat(target).st_mode)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sock"]
    finally:
        server.close()


@needs_unix_sockets
def test_check_writable_refuses_a_symlink_to_a_socket_with_the_writers_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _bind(tmp_path, "sock", monkeypatch)
    try:
        link = tmp_path / "out.json"
        link.symlink_to(tmp_path / "sock")
        written = _writer_error(link)
        refused = _refusal(lambda: check_writable(link))
        assert type(refused) is type(written)
        assert refused.errno == written.errno
        assert link.is_symlink()
        assert stat.S_ISSOCK(os.stat(link).st_mode)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json", "sock"]
    finally:
        server.close()


@needs_unix_sockets
@not_root
def test_check_writable_and_the_writer_both_refuse_a_mode_000_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Which errno a socket with no permission bits gets from `open` differs by
    # platform, so only the refusal itself is compared. This one was already
    # refused before #444, by the permission check.
    server = _bind(tmp_path, "sock", monkeypatch)
    try:
        target = tmp_path / "sock"
        target.chmod(0o000)
        _writer_error(target)
        _refusal(lambda: check_writable(target))
        assert stat.S_ISSOCK(os.lstat(target).st_mode)
    finally:
        server.close()


@needs_unix_sockets
def test_run_eval_replaces_no_suite_file_when_the_last_one_is_a_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The partial write the pre-flight exists to prevent: exit 2 with the two
    # earlier suite files already replaced.
    out_dir = tmp_path / "current"
    out_dir.mkdir()
    earlier = [out_dir / f"{suite}.json" for suite in run_eval.SUITES[:-1]]
    assert len(earlier) >= 2
    for path in earlier:
        path.write_text("previous run\n", encoding="utf-8")
    inodes = [os.stat(path).st_ino for path in earlier]
    last = f"{run_eval.SUITES[-1]}.json"
    server = _bind(out_dir, last, monkeypatch)
    try:
        monkeypatch.setattr(run_eval, "CURRENT_DIR", out_dir)
        assert run_eval.main([]) == 2
        assert "::error::" in capsys.readouterr().err
        for path, inode in zip(earlier, inodes, strict=True):
            assert path.read_text(encoding="utf-8") == "previous run\n"
            assert os.stat(path).st_ino == inode
        assert stat.S_ISSOCK(os.lstat(out_dir / last).st_mode)
        assert sorted(p.name for p in out_dir.iterdir()) == sorted(
            f"{suite}.json" for suite in run_eval.SUITES
        )
    finally:
        server.close()


# -- controls: what #439 fixed still holds --------------------------------------


def test_control_dev_null_still_passes_the_preflight_and_the_write() -> None:
    # A device that is not a descriptor alias keeps the #439 rule.
    check_writable(os.devnull)
    atomic_write_text(os.devnull, "discarded\n")
    assert stat.S_ISCHR(os.stat(os.devnull).st_mode)


def test_control_regular_file_is_still_replaced_by_rename(tmp_path: Path) -> None:
    # The opposite of the redirected-file tests: a path that is NOT a
    # descriptor alias still gets a new inode, which is what makes the write
    # atomic for a concurrent reader.
    target = tmp_path / "r.json"
    target.write_text("old\n", encoding="utf-8")
    before = os.stat(target).st_ino
    check_writable(target)
    atomic_write_text(target, "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert os.stat(target).st_ino != before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json"]
