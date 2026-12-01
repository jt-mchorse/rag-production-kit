"""`atomic_write_text` writes straight through a device, FIFO or socket (#439).

The temp-file-plus-rename path is wrong for a destination that is not a
regular file. The temp file goes beside the node, so ``--out /dev/null``
failed with ``PermissionError`` naming ``/dev/.null.<hex>.tmp``; and where the
directory is writable the rename swapped the node for a regular file, so a
FIFO's reader never received anything. `Path.write_text`, the call the helper
replaced, opens the node and writes into it.

The rule under test: after the symlink resolve, a target that EXISTS and is
neither a regular file nor a directory is opened and written, with no temp
file, rename, fsync, chmod or parent mkdir. `check_writable` answers for such
a target from the node's own write permission, without opening it and without
asking its parent. Everything else behaves as before; the controls at the
bottom pin that.

No FIFO test here can hang the suite. The reader opens the FIFO non-blocking
and polls against a deadline, so its thread always ends; the writer and the
pre-flight run on daemon threads joined with a timeout.
"""

from __future__ import annotations

import errno
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from evals import run_eval
from rag_kit.io_utils import atomic_write_text, check_writable

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX special files")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TIMEOUT_S = 10.0

needs_mkfifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is not available")
not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses permission bits",
)


class _FifoReader:
    """Reads everything written to a FIFO, on a thread that always ends.

    The FIFO is opened ``O_NONBLOCK`` so the open returns with no writer
    present, then polled until a writer has come and gone or the deadline
    passes. `ready` is set once the read end is open, which is what lets a
    writer's blocking open return.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = b""
        self.ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            self.ready.set()
            deadline = time.monotonic() + _TIMEOUT_S
            while time.monotonic() < deadline:
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    chunk = None  # a writer is connected and has sent nothing yet
                if chunk:
                    self.data += chunk
                elif chunk == b"" and self.data:
                    return  # the writer closed after sending
                else:
                    time.sleep(0.01)
        finally:
            os.close(fd)

    def start(self) -> None:
        self._thread.start()
        assert self.ready.wait(_TIMEOUT_S), "the FIFO reader never opened its end"

    def finish(self) -> bytes:
        self._thread.join(_TIMEOUT_S + 5)
        assert not self._thread.is_alive(), "the FIFO reader did not finish"
        return self.data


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


def _is_fifo(path: Path) -> bool:
    return stat.S_ISFIFO(os.lstat(path).st_mode)


@pytest.fixture
def fifo(tmp_path: Path) -> Path:
    path = tmp_path / "pipe"
    os.mkfifo(path)
    return path


@pytest.fixture
def readonly_dir_fifo(tmp_path: Path) -> Iterator[Path]:
    """A writable FIFO inside a 0555 directory; made writable again for cleanup."""
    parent = tmp_path / "ro"
    parent.mkdir()
    path = parent / "pipe"
    os.mkfifo(path)
    parent.chmod(0o555)
    yield path
    parent.chmod(0o755)


# -- /dev/null ----------------------------------------------------------------


def test_dev_null_is_written_through() -> None:
    atomic_write_text(os.devnull, "discarded\n")
    assert stat.S_ISCHR(os.stat(os.devnull).st_mode)


def test_symlink_to_dev_null_is_written_through(tmp_path: Path) -> None:
    # The kind check runs on the resolved target, so a link to a device counts.
    link = tmp_path / "out.json"
    link.symlink_to(os.devnull)
    atomic_write_text(link, "discarded\n")
    assert link.is_symlink()
    assert stat.S_ISCHR(os.stat(link).st_mode)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


def test_check_writable_accepts_dev_null_and_a_link_to_it(tmp_path: Path) -> None:
    # `/dev` is not writable by an ordinary user; the node is. The answer
    # comes from the node.
    check_writable(os.devnull)
    link = tmp_path / "out.json"
    link.symlink_to(os.devnull)
    check_writable(link)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


def test_bench_streaming_out_dev_null_exits_0() -> None:
    # Subprocess, as in tests/test_bench_streaming_exit_contract.py: the exit
    # code is only real once the module guard has had its say (#172).
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.bench_streaming", "--n", "3", "--out", os.devnull],
        cwd=str(_REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "::error::" not in proc.stderr
    assert stat.S_ISCHR(os.stat(os.devnull).st_mode)


def test_run_eval_with_a_suite_file_linked_to_dev_null_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `write_runs` pre-flights every suite file with `check_writable` before
    # writing any. A link to a device must pass that check and the write.
    out_dir = tmp_path / "current"
    out_dir.mkdir()
    discarded = run_eval.SUITES[-1]
    (out_dir / f"{discarded}.json").symlink_to(os.devnull)
    monkeypatch.setattr(run_eval, "CURRENT_DIR", out_dir)
    assert run_eval.main([]) == 0
    assert (out_dir / f"{discarded}.json").is_symlink()
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(
        f"{suite}.json" for suite in run_eval.SUITES
    )
    for suite in run_eval.SUITES[:-1]:
        assert (out_dir / f"{suite}.json").stat().st_size > 0


# -- FIFO ---------------------------------------------------------------------


@needs_mkfifo
def test_fifo_reader_receives_the_text_and_the_fifo_survives(fifo: Path) -> None:
    reader = _FifoReader(fifo)
    reader.start()
    _run_with_timeout(lambda: atomic_write_text(fifo, "café ✓\nsecond line\n"))
    # UTF-8, and "\n" left alone: the bytes the temp file would have held.
    assert reader.finish() == "café ✓\nsecond line\n".encode()
    assert _is_fifo(fifo)
    assert sorted(p.name for p in fifo.parent.iterdir()) == ["pipe"]


@needs_mkfifo
def test_symlink_to_a_fifo_is_written_through(fifo: Path, tmp_path: Path) -> None:
    link = tmp_path / "out.json"
    link.symlink_to(fifo)
    reader = _FifoReader(fifo)
    reader.start()
    _run_with_timeout(lambda: atomic_write_text(link, "data\n"))
    assert reader.finish() == b"data\n"
    assert link.is_symlink()
    assert _is_fifo(fifo)


@needs_mkfifo
@not_root
def test_fifo_in_a_readonly_directory_is_written_through(readonly_dir_fifo: Path) -> None:
    # Nothing is created beside the node, so its parent's mode does not matter
    # to the pre-flight or to the write.
    _run_with_timeout(lambda: check_writable(readonly_dir_fifo))
    reader = _FifoReader(readonly_dir_fifo)
    reader.start()
    _run_with_timeout(lambda: atomic_write_text(readonly_dir_fifo, "data\n"))
    assert reader.finish() == b"data\n"
    assert _is_fifo(readonly_dir_fifo)
    assert sorted(p.name for p in readonly_dir_fifo.parent.iterdir()) == ["pipe"]


@needs_mkfifo
def test_check_writable_does_not_open_a_fifo_with_no_reader(fifo: Path) -> None:
    # Opening a FIFO for writing blocks until a reader arrives. The pre-flight
    # must answer from the permission bits alone.
    _run_with_timeout(lambda: check_writable(fifo))
    assert _is_fifo(fifo)


@needs_mkfifo
@not_root
def test_check_writable_refuses_a_readonly_fifo_naming_it(fifo: Path) -> None:
    fifo.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        _run_with_timeout(lambda: check_writable(fifo))
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(fifo)


@needs_mkfifo
@not_root
def test_writing_a_readonly_fifo_raises_the_opens_own_error(fifo: Path) -> None:
    # The open's `OSError` propagates unchanged, and the node is not replaced.
    fifo.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        _run_with_timeout(lambda: atomic_write_text(fifo, "data\n"))
    assert excinfo.value.errno == errno.EACCES
    assert _is_fifo(fifo)
    assert sorted(p.name for p in fifo.parent.iterdir()) == ["pipe"]


# -- socket -------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix domain sockets")
def test_socket_target_raises_oserror_and_stays_a_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A socket cannot be opened as a file, and `Path.write_text` says so with
    # the kernel's own error. Before, the rename replaced the socket with a
    # regular file and reported success. Bound by a relative name because a
    # socket path is limited to about 100 bytes and tmp_path can be longer.
    monkeypatch.chdir(tmp_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind("sock")
        target = tmp_path / "sock"
        try:
            target.write_text("data\n", encoding="utf-8")
        except OSError as exc:
            plain = exc
        else:
            pytest.fail("Path.write_text opened a socket as a file")
        with pytest.raises(type(plain)) as excinfo:
            _run_with_timeout(lambda: atomic_write_text(target, "data\n"))
        assert excinfo.value.errno == plain.errno
        assert stat.S_ISSOCK(os.lstat(target).st_mode)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["sock"]
    finally:
        server.close()


# -- controls: every other target kind behaves as before ----------------------


def test_control_regular_file_is_replaced_by_rename(tmp_path: Path) -> None:
    # A regular file still takes the temp+rename path: the inode changes,
    # which is what makes the write atomic for a concurrent reader.
    target = tmp_path / "r.json"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    before = os.stat(target).st_ino
    check_writable(target)
    atomic_write_text(target, "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert os.stat(target).st_ino != before
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json"]


def test_control_missing_target_is_created_with_its_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "r.json"
    check_writable(target)
    atomic_write_text(target, "fresh\n")
    assert target.read_text(encoding="utf-8") == "fresh\n"
    assert stat.S_ISREG(os.lstat(target).st_mode)


@not_root
def test_control_readonly_file_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o444)
    try:
        with pytest.raises(PermissionError) as excinfo:
            check_writable(target)
        assert excinfo.value.errno == errno.EACCES
        with pytest.raises(PermissionError):
            atomic_write_text(target, "new\n")
        assert target.read_text(encoding="utf-8") == "old\n"
    finally:
        target.chmod(0o644)


def test_control_directory_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        check_writable(target)
    with pytest.raises(IsADirectoryError):
        atomic_write_text(target, "new\n")
    assert target.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


@not_root
def test_control_unusable_parent_is_still_refused(tmp_path: Path) -> None:
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            check_writable(parent / "r.json")
        with pytest.raises(PermissionError):
            atomic_write_text(parent / "r.json", "new\n")
        assert list(parent.iterdir()) == []
    finally:
        parent.chmod(0o755)
