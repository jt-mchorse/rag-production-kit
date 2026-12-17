"""Text written to `/dev/stdout` lands after what the process already printed (#446).

`scripts/bench_streaming.py --out /dev/stdout` prints its table and then writes
the JSON. Before #446 the output held the JSON first whenever stdout was not a
terminal: the table sat in Python's buffer while `atomic_write_text` opened
`/dev/stdout` as a second file object and wrote through that, and the table
only reached the file or pipe at interpreter exit. The test #445 added for
that command asserted the exit code and the file's identity, so it passed with
the order inverted.

The writer now flushes `sys.stdout` and `sys.stderr` and writes to a duplicate
of the descriptor the path names. These tests pin the ORDER, for `> file`,
`>> file` and a pipe, and the exact bytes where the child's output is fixed.
Nothing here is one platform's answer: a duplicate shares the descriptor's
offset and append flag on Linux and macOS alike.

Every case runs in a child process with a timeout, so pytest's capture of
descriptors 1 and 2 is not involved.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CHILD_TIMEOUT_S = 120
_TABLE_MARKER = "Streaming pipeline benchmark"
_EARLIER = b"a line the file already held\n"
_WRITTEN = "café ✓\nsecond line\n".encode()

# The child prints through `sys.argv[2]` WITHOUT flushing, writes the text to
# the path in `sys.argv[1]`, then prints again. `sys.argv[2]` is "stdout" or
# "stderr".
_PRINT_WRITE_PRINT_CHILD = """
import sys
from rag_kit.io_utils import atomic_write_text
target, stream = sys.argv[1], getattr(sys, sys.argv[2])
stream.write("printed before\\n")
atomic_write_text(target, "caf\\u00e9 \\u2713\\nsecond line\\n")
stream.write("printed after\\n")
"""
_EXPECTED = b"printed before\n" + _WRITTEN + b"printed after\n"


def _print_write_print(
    target: str, stream: str = "stdout", **kwargs: Any
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-c", _PRINT_WRITE_PRINT_CHILD, target, stream],
        cwd=str(_REPO_ROOT),
        check=False,
        timeout=_CHILD_TIMEOUT_S,
        **kwargs,
    )


def _bench(**kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "scripts.bench_streaming", "--n", "3", "--out", "/dev/stdout"],
        cwd=str(_REPO_ROOT),
        check=False,
        timeout=_CHILD_TIMEOUT_S,
        **kwargs,
    )


def _assert_table_then_json(output: bytes) -> None:
    """The table comes first and everything from the first `{` line on is the JSON."""
    text = output.decode("utf-8")
    table, brace, rest = text.partition("{\n")
    assert brace, f"no JSON object in the output: {text!r}"
    assert _TABLE_MARKER in table, f"the table is not before the JSON: {text[:200]!r}"
    summary = json.loads(brace + rest)
    assert isinstance(summary, dict), summary
    assert "generating" in summary, summary
    assert _TABLE_MARKER not in rest


# -- the command from the issue ------------------------------------------------


def test_bench_streaming_redirected_to_a_file_holds_the_table_then_the_json(
    tmp_path: Path,
) -> None:
    out = tmp_path / "bench.out"
    with open(out, "wb") as handle:
        proc = _bench(stdout=handle, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    _assert_table_then_json(out.read_bytes())


def test_bench_streaming_appended_to_a_file_keeps_the_earlier_line_then_table_then_json(
    tmp_path: Path,
) -> None:
    out = tmp_path / "bench.out"
    out.write_bytes(_EARLIER)
    with open(out, "ab") as handle:
        proc = _bench(stdout=handle, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    written = out.read_bytes()
    assert written.startswith(_EARLIER)
    _assert_table_then_json(written[len(_EARLIER) :])


def test_bench_streaming_piped_delivers_the_table_then_the_json() -> None:
    proc = _bench(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    _assert_table_then_json(proc.stdout)


# -- the helper, with output whose bytes are fixed -----------------------------


def _own_stdout_paths() -> list[str]:
    paths = ["/dev/stdout", "/dev/fd/1"]
    if os.path.exists("/proc/self/fd/1"):
        paths.append("/proc/self/fd/1")
    return paths


@pytest.mark.parametrize("target", _own_stdout_paths())
def test_text_lands_between_what_was_printed_before_and_after_in_a_file(
    tmp_path: Path, target: str
) -> None:
    out = tmp_path / "out.txt"
    with open(out, "wb") as handle:
        proc = _print_write_print(target, stdout=handle, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert out.read_bytes() == _EXPECTED
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.txt"]


@pytest.mark.parametrize("target", _own_stdout_paths())
def test_text_lands_in_order_after_the_earlier_line_of_an_appended_file(
    tmp_path: Path, target: str
) -> None:
    out = tmp_path / "out.txt"
    out.write_bytes(_EARLIER)
    with open(out, "ab") as handle:
        proc = _print_write_print(target, stdout=handle, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert out.read_bytes() == _EARLIER + _EXPECTED


@pytest.mark.parametrize("target", _own_stdout_paths())
def test_text_reaches_a_pipe_reader_in_order(target: str) -> None:
    proc = _print_write_print(target, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert proc.stdout == _EXPECTED


def test_text_lands_in_order_on_stderr_redirected_to_a_file(tmp_path: Path) -> None:
    # `sys.stderr` is line-buffered even when it is a file, so the line printed
    # before was already there on the unfixed code. What that code got wrong on
    # Linux is the fresh open of `/dev/stderr` with mode "w".
    out = tmp_path / "err.txt"
    with open(out, "wb") as handle:
        proc = _print_write_print(
            "/dev/stderr", stream="stderr", stdout=subprocess.PIPE, stderr=handle
        )
    assert proc.returncode == 0
    assert out.read_bytes() == _EXPECTED


def test_stdout_text_is_flushed_before_a_write_to_stderr_sharing_the_same_file(
    tmp_path: Path,
) -> None:
    # `cmd --out /dev/stderr > log 2>&1`: one open file behind both descriptors.
    # The line printed to stdout comes first only if stdout is flushed before
    # the write, whichever of the two descriptors the path names.
    out = tmp_path / "log.txt"
    with open(out, "wb") as handle:
        proc = _print_write_print("/dev/stderr", stdout=handle, stderr=subprocess.STDOUT)
    assert proc.returncode == 0
    assert out.read_bytes() == _EXPECTED


# -- what the duplicate does and does not do -----------------------------------

# The child opens the scratch file read-write, reads its first line, writes
# through `/dev/fd/N`, and reports the lowest free descriptor number before and
# after 20 writes plus one refused write (a read-only descriptor).
_OFFSET_AND_LEAK_CHILD = """
import json, os, sys
from rag_kit.io_utils import atomic_write_text
path, report = sys.argv[1], sys.argv[2]
fd = os.open(path, os.O_RDWR)
os.read(fd, len(b"line one\\n"))
read_only = os.open(path, os.O_RDONLY)
probe = os.dup(fd)
os.close(probe)
for _ in range(20):
    atomic_write_text(f"/dev/fd/{fd}", "X")
try:
    atomic_write_text(f"/dev/fd/{read_only}", "never written")
    refused = "not refused"
except OSError as exc:
    refused = type(exc).__name__
after = os.dup(fd)
os.close(after)
with open(report, "w", encoding="utf-8") as out:
    json.dump({"lowest_free_before": probe, "lowest_free_after": after, "refused": refused}, out)
"""


def test_write_lands_at_the_descriptors_offset_and_leaves_no_descriptor_open(
    tmp_path: Path,
) -> None:
    # The text goes where the descriptor is, over what is there, and the rest
    # of the file is kept: a duplicate shares the offset and truncates nothing.
    # The duplicate is closed after every write and after a refused one, so the
    # lowest free descriptor number is the same afterwards.
    scratch = tmp_path / "scratch.txt"
    scratch.write_bytes(b"line one\n" + b"." * 30 + b"\n")
    report = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, "-c", _OFFSET_AND_LEAK_CHILD, str(scratch), str(report)],
        cwd=str(_REPO_ROOT),
        check=False,
        capture_output=True,
        timeout=_CHILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert scratch.read_bytes() == b"line one\n" + b"X" * 20 + b"." * 10 + b"\n"
    outcome = json.loads(report.read_text(encoding="utf-8"))
    assert outcome["refused"] == "OSError", outcome
    assert outcome["lowest_free_after"] == outcome["lowest_free_before"], outcome
