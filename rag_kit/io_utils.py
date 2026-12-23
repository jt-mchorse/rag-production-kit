"""Atomic write helper, and the copy a frozen record needs for a free-form field.

`Path.write_text` is not atomic: SIGINT/SIGTERM/disk-full/OOM between
the implicit `open(..., "w")` truncate and `close()` flush leaves the
destination zero-length or partial. The eval action's composite
sticky comment (`evals/run_eval.py::_post_composite_comment`) parses
the three per-suite JSONs that `write_runs` emits, so a half-written
suite file corrupts the PR comment or fails the workflow with a
cryptic `JSONDecodeError`.

Pattern matches `llm-eval-harness/eval_harness/cli.py::_atomic_write_text`
(#48 there), `llm-cost-optimizer/scripts/_io.py::atomic_write_text`
(#42 there), and `prompt-regression-suite/prompt_regression/io.py::atomic_write_text`
(#39 there). Portfolio-wide uniformity is intentional.
"""

from __future__ import annotations

import contextlib
import errno
import io
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:  # POSIX only; a descriptor alias does not exist anywhere else.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

# Cap the target basename's contribution to the temp filename. The temp name
# is `.<base>.<random>.tmp`; the affixes add ~20 bytes, so prepending a full
# basename that is itself near NAME_MAX (255 on ext4/APFS) overflows the limit
# and the write fails with `OSError: [Errno 63] File name too long` — even
# though a plain `Path.write_text` of that same target succeeds (#128, sibling
# of mcp-server-cookbook#96). The base in the temp name is cosmetic
# (`ls`-ability); uniqueness comes from the random component `_open_temp` adds,
# so truncating it is safe. Budget is in BYTES (NAME_MAX is a byte limit) and we
# trim on a char boundary so multibyte names are never split mid-codepoint.
_MAX_TEMP_BASE_BYTES = 200


def _name_bytes(base: str) -> int:
    """Length of *base* in the bytes the filesystem actually sees.

    `os.fsencode`, not `base.encode("utf-8")` (#199). Both halves of the
    comment above are true and the old implementation still counted the wrong
    bytes: NAME_MAX limits the bytes handed to the kernel, which is
    `os.fsencode` — `sys.getfilesystemencoding()` together with
    `sys.getfilesystemencodeerrors()`, i.e. `surrogateescape` on POSIX.

    That handler is why the distinction bites rather than being pedantry. A
    path byte that is not valid UTF-8 arrives in Python as a lone surrogate in
    `U+DC80..U+DCFF`, and strict `str.encode("utf-8")` refuses to encode it —
    so `_cap_base_for_temp` used to raise `UnicodeEncodeError` on a destination
    the OS can name, *before* reaching the length question. `sys.argv` decodes
    with the same handler, so `bench_streaming --out $'bench\\xff.json'` is
    enough to produce one.

    `UnicodeEncodeError` is a `ValueError`, so it is not an `OSError` and
    neither write-seam guard catches it. `scripts/bench_streaming.py` lists
    what it is guarding — "a file parent (FileExistsError), a directory target
    (IsADirectoryError), a read-only parent (PermissionError)" — three members
    of one class, where the population is *ways an operator-supplied `--out`
    can be unusable*. An unencodable name is a fourth, and it produced exactly
    the outcome that comment describes: the full benchmark table printed, then
    a traceback at exit 1.

    `os.fsencode` never raises: `surrogateescape` on POSIX, `surrogatepass` on
    Windows, so every `str` a `Path` can hold round-trips. For a name that is
    valid UTF-8 it returns exactly the old number, so the budget is unchanged
    for every name that worked before.
    """
    return len(os.fsencode(base))


def _cap_base_for_temp(base: str) -> str:
    if _name_bytes(base) <= _MAX_TEMP_BASE_BYTES:
        return base
    out = base
    while out and _name_bytes(out) > _MAX_TEMP_BASE_BYTES:
        out = out[:-1]
    return out


# Retries for a temp-name collision. Eight hex chars is 2**32 names per
# base, so a single collision is already vanishingly rare.
_TEMP_NAME_ATTEMPTS = 100


def _open_temp(target: Path) -> tuple[int, Path]:
    """Create `.<base>.<random>.tmp` beside *target*, honouring the umask.

    `tempfile.NamedTemporaryFile` / `mkstemp` always create **0600**, whatever
    the umask, and `os.replace` carries that mode onto the target, so every
    file this helper wrote was owner-only and an overwrite demoted an existing
    0644 file to 0600 -- which the `Path.write_text` it replaced never did
    (#247, portfolio-ops#81). Creating with `0o666` lets the *kernel* apply the
    umask. Reading the umask instead (`os.umask(0); os.umask(old)`) would set a
    process-wide umask of 0 for every other thread in between.
    """
    base = _cap_base_for_temp(target.name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for _ in range(_TEMP_NAME_ATTEMPTS):
        candidate = target.parent / f".{base}.{secrets.token_hex(4)}.tmp"
        try:
            return os.open(candidate, flags, 0o666), candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"no usable temporary name beside {target}")


def _resolve_symlinked_target(target: Path) -> Path:
    """The file a write to *target* lands in: through a symlink, as `write_text` does (#296).

    `os.replace` renames onto the LINK, not the file it points at. So a
    symlinked destination became a regular file and the linked file kept its
    old contents, while the `Path.write_text` this helper replaced writes
    through the link. The mode copy below already followed the link
    (`os.stat`), so the linked file's mode was copied onto a file that then
    replaced the link instead (python-async-llm-pipelines#157).

    Resolving here also places the temp file beside the RESOLVED file, which
    keeps the rename on one filesystem when the link points at a different
    one, and gives `_open_temp` the resolved basename to cap. A dangling link
    resolves to the path it names, and the write creates that file, as
    `write_text` would. With a link loop, non-strict `realpath` returns the
    path unresolved, and the mode copy's `os.stat` raises `OSError` (ELOOP),
    which is the error the write-seam guards already translate. A plain path
    comes back unchanged.
    """
    if not target.is_symlink():
        return target
    return Path(os.path.realpath(target))


def _refuse_unwritable_target(target: Path) -> None:
    """Raise `PermissionError` if *target* exists and cannot be written (#432).

    `os.replace` swaps the directory ENTRY, so only the directory's write bit
    is checked and the target's own is never consulted: a `chmod 444` output
    was silently rewritten, contents replaced and mode still 0444.
    `Path.write_text`, the call this helper replaced, opens the file for
    writing and fails with `EACCES`. Raising the same error here, before the
    temp file exists, keeps that contract and leaves nothing behind; the
    `except OSError` write seams in `evals/run_eval.py` and
    `scripts/bench_streaming.py` turn it into exit 2, as their comments say
    they do for an unwritable target.

    `os.access` asks the kernel the same question the open would, so root
    (which `Path.write_text` lets through) still writes. The `os.stat` first
    keeps a missing target -- the create case -- out of the check, and lets a
    link loop raise its own `ELOOP` rather than a misleading `EACCES`. Like
    `Path.write_text`, this is a check at open time, not a lock: a `chmod`
    racing the write is not covered. Ported from prompt-regression-suite#318.
    """
    try:
        os.stat(target)
    except FileNotFoundError:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))


def _is_non_regular_target(target: Path) -> bool:
    """True if *target* exists and is neither a regular file nor a directory (#439).

    A character device (`/dev/null`), a FIFO, a socket. Temp-file-plus-rename
    is wrong for all of them: the temp file goes beside the node (`/dev` is
    not writable, so `--out /dev/null` failed naming a temp file nobody asked
    for), and where the directory is writable the rename swaps the node for a
    regular file, so a FIFO's reader waits forever. `Path.write_text` opens
    the node and writes through it. Called after the symlink resolve, so a
    link to such a node counts. A missing target is the create case; a link
    loop raises its own `ELOOP` here.
    """
    try:
        mode = os.stat(target).st_mode
    except FileNotFoundError:
        return False
    return not stat.S_ISREG(mode) and not stat.S_ISDIR(mode)


# A path that names an open descriptor rather than a directory entry.
# `/dev/stdout` is a link to one of the others on both Linux
# (`/proc/self/fd/1`) and macOS (`fd/1`, i.e. `/dev/fd/1`).
_DESCRIPTOR_ALIAS = re.compile(
    r"/dev/fd/(?P<dev_fd>[0-9]+)"
    r"|/dev/std(?P<std>in|out|err)"
    r"|/proc/(?P<owner>self|thread-self|[0-9]+)(?:/task/[0-9]+)?/fd/(?P<proc_fd>[0-9]+)"
)
_STANDARD_STREAM_FDS = {"in": 0, "out": 1, "err": 2}

# A descriptor is a C `int`, so its number has at most this many digits once
# leading zeros are dropped (`2**31 - 1` has ten). A longer run of digits in a
# descriptor path names no descriptor, and is never handed to `int()`: past
# 4300 digits `int()` raises `ValueError` (#450). See `_descriptor_number`.
_MAX_DESCRIPTOR_DIGITS = 10

# What `_descriptor_number` returns for such a run: the number no descriptor
# has, which `fstat` and `dup` both refuse with `EBADF`.
_NO_DESCRIPTOR = -1

# Longest symlink chain followed while looking for a descriptor alias. The
# kernel gives up at 40 on Linux and 32 on macOS, so a longer chain is a loop.
_MAX_LINK_HOPS = 40

# Linux opens `/proc/<pid>/fd/N` as a NEW open of whatever the descriptor refers
# to, so a socket behind it is refused like a socket path. macOS and the BSDs
# duplicate descriptor N instead, and a write to a socket descriptor succeeds.
# Only asked for another process's descriptor: one of our own is never opened
# by path (see `_write_own_descriptor`).
_DESCRIPTOR_PATH_REOPENS = sys.platform.startswith("linux")


def _descriptor_alias_match(path: Path) -> re.Match[str] | None:
    """The `_DESCRIPTOR_ALIAS` match for *path* or for a link on the way to what it names.

    Each hop is compared with its directory resolved, so `/dev/fd/1` matches on
    Linux, where `/dev/fd` is itself a link to `/proc/self/fd`, and so does a
    path reaching `/dev/fd` through a linked directory. Nothing is opened. A
    name that is not a link ends the walk; so does a chain longer than the
    kernel would follow, which is left to raise its own `ELOOP` later.
    """
    current = os.path.abspath(path)
    for _ in range(_MAX_LINK_HOPS):
        head, tail = os.path.split(current)
        resolved_head = os.path.realpath(head)
        match = _DESCRIPTOR_ALIAS.fullmatch(current) or _DESCRIPTOR_ALIAS.fullmatch(
            os.path.join(resolved_head, tail)
        )
        if match is not None:
            return match
        try:
            link = os.readlink(current)
        except OSError:
            return None
        current = os.path.normpath(os.path.join(resolved_head, link))
    return None


def _is_descriptor_alias(path: Path) -> bool:
    """True if *path*, or any link on the way to what it names, is a descriptor alias (#444).

    `/dev/fd/N`, `/proc/self/fd/N`, `/proc/<pid>/fd/N`, `/dev/stdin`,
    `/dev/stdout`, `/dev/stderr`, or a symlink chain that reaches one. Asked of
    the path AS GIVEN, because resolving it erases the answer. With stdout
    redirected to a file, Linux resolves `/dev/stdout` to that file's real path
    and macOS reports `/dev/fd/1` as a regular file, so the writer took the
    temp-plus-rename path: on macOS the temp file went into `/dev/fd` and
    `--out /dev/stdout > file` failed naming `/dev/fd/.1.<hex>.tmp`. With stdout
    a pipe, Linux resolves it to a `pipe:[N]` name that does not exist as a
    path at all. See `_descriptor_alias_match` for how the name is walked.
    """
    return _descriptor_alias_match(path) is not None


def _descriptor_number(digits: str) -> int:
    """The descriptor number a run of *digits* in a descriptor path spells (#450).

    Leading zeros do not count, as they do not for `int()`: `/dev/fd/01` is
    descriptor 1. A run with more than `_MAX_DESCRIPTOR_DIGITS` digits after
    them is `_NO_DESCRIPTOR`, whatever its length, so no input reaches the
    4300-digit limit at which `int()` raises a `ValueError` that no write seam
    catches. `/dev/fd/<4301 digits>` was that traceback at exit 1 where
    `/dev/fd/<4300 digits>` was `EBADF` at exit 2.
    """
    significant = digits.lstrip("0")
    if len(significant) > _MAX_DESCRIPTOR_DIGITS:
        return _NO_DESCRIPTOR
    return int(significant or "0")


def _own_descriptor(path: Path) -> int | None:
    """The descriptor number of THIS process that *path* names, or `None` (#446).

    `/dev/stdin|stdout|stderr`, `/dev/fd/N`, `/proc/self/fd/N`,
    `/proc/thread-self/fd/N` and `/proc/<this pid>/...fd/N`, or a link to one.
    Another process's `/proc/<pid>/fd/N` is a descriptor alias but not one of
    ours: there is nothing to duplicate, so it stays on the open-as-given path.
    Only the name is read here; whether descriptor N is open and writable is
    `_check_own_descriptor`'s question. An N too long to be a descriptor
    number is still one of ours, and comes back as `_NO_DESCRIPTOR` so that
    the same question refuses it.
    """
    match = _descriptor_alias_match(path)
    if match is None:
        return None
    if match["std"] is not None:
        return _STANDARD_STREAM_FDS[match["std"]]
    if match["dev_fd"] is not None:
        return _descriptor_number(match["dev_fd"])
    if match["owner"] in ("self", "thread-self", str(os.getpid())):
        return _descriptor_number(match["proc_fd"])
    return None


def _bad_descriptor(path: Path) -> OSError:
    return OSError(errno.EBADF, os.strerror(errno.EBADF), str(path))


def _check_own_descriptor(fd: int, path: Path) -> None:
    """Raise `OSError(EBADF)` naming *path* if descriptor *fd* cannot be written (#446).

    The one answer `check_writable` and the writer share, so they cannot
    disagree. Not open: `fstat` says `EBADF`, and says it for
    `_NO_DESCRIPTOR`, which stands for a digit run too long to be a number
    (#450). A number that is short enough but too large for a C `int` makes
    `fstat` raise `OverflowError`, which no write seam catches, so it is
    reported as the same `EBADF`. Open but not for writing (a
    read-only file, a directory, the read end of a pipe): a `write` to it fails
    with `EBADF`, and the access mode says so without writing anything.

    Nothing about the path's permission bits is asked. The descriptor is
    already open, and its access mode is what a write to it obeys: `> file`
    followed by `chmod 444 file` still writes.
    """
    try:
        os.fstat(fd)
    except OverflowError:
        raise _bad_descriptor(path) from None
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, str(path)) from None
    if fcntl is not None and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
        raise _bad_descriptor(path)


def _write_own_descriptor(fd: int, path: Path, text: str) -> None:
    """Write *text* to this process's open descriptor *fd*, which *path* names (#446).

    To a duplicate of the descriptor, not to a fresh open of the path. A
    duplicate shares the descriptor's file offset and its append flag, so the
    text lands where the descriptor already is: after what this process has
    printed, and after the earlier lines of a `>> log` redirect. Nothing is
    truncated. Opening the path does that on macOS, where `/dev/fd/N`
    duplicates the descriptor, but on Linux `/proc/self/fd/N` is a second,
    independent open of the file with its own offset 0, and mode "w" truncates
    what was already printed there. Duplicating gives one result on both.

    `sys.stdout` and `sys.stderr` are flushed first. Text printed through them
    sits in Python's buffer whenever the stream is not a terminal, and without
    the flush it reached the file or pipe AFTER this write, at interpreter
    exit: `bench_streaming --out /dev/stdout > file` held the JSON first and
    the table it had printed earlier second.

    The bytes go through `os.write` on the duplicate, which is closed on every
    path out. A failed write raises the kernel's `OSError` with *path* as its
    filename, which the CLI write seams turn into exit 2.
    """
    for stream in (sys.stdout, sys.stderr):
        # A closed or detached stream (ValueError), one replaced by `None`
        # (AttributeError) or one whose reader has gone (OSError) has nothing
        # this write can be put behind.
        with contextlib.suppress(OSError, ValueError, AttributeError):
            stream.flush()
    _check_own_descriptor(fd, path)
    data = text.encode("utf-8")
    try:
        duplicate = os.dup(fd)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(duplicate, view) :]
        finally:
            os.close(duplicate)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, str(path)) from None


def _socket_open_error(target: Path) -> OSError:
    """The error `open(target, "w")` raises when *target* is a socket (#444).

    A socket cannot be opened as a file. Linux says `ENXIO`; macOS and the
    BSDs say `EOPNOTSUPP`. `check_writable` raises this from the `stat` result,
    so it reports the writer's error without opening anything.
    """
    code = errno.ENXIO if sys.platform.startswith("linux") else errno.EOPNOTSUPP
    return OSError(code, os.strerror(code), str(target))


def check_writable(path: str | Path) -> None:
    """Raise an `OSError` for a *path* `atomic_write_text` would fail to write.

    For a caller that writes several files in turn: checking every target
    first refuses an unwritable one before any of the others has been
    replaced. Same resolution as the writer, so a symlink is checked at the
    file it names. Refused: a read-only file (`PermissionError`, the writer's
    own check), a directory (`IsADirectoryError`, which the writer's rename
    raises), and a directory the temp file cannot be created in -- the
    nearest existing ancestor of the resolved file is not a directory
    (`NotADirectoryError`) or not writable and searchable (`PermissionError`).

    The parent cannot be left to the first write (#436). A symlinked target's
    resolved parent is its own, not one shared with its siblings, so a link
    into a read-only directory failed on the temp file only after the files
    before it had been replaced; and a directory target is not a parent
    problem at all. A missing target in a missing directory is the create
    case: the writer makes the directories, so only the first one that exists
    is asked about. A link loop raises its own `ELOOP` from the first check.
    Like the writer's own check, this is a check, not a lock.

    An existing target that is neither a regular file nor a directory -- a
    device, a FIFO, a socket -- is written straight through by the writer, with
    no temp file (#439). So the answer for it comes from the node's own write
    permission (`PermissionError`) and its parent is not asked about:
    `/dev/null` is writable though `/dev` is not. A socket is refused whatever
    its mode, with the error the writer's `open` raises for a writable one
    (`ENXIO` on Linux, `EOPNOTSUPP` on macOS): it passed this check and then
    failed the write, after the files before it had been replaced (#444). The
    answer comes from `stat`; the socket is not opened or connected to.

    A path naming one of this process's own descriptors (`/dev/stdout`,
    `/dev/fd/N`, `/proc/self/fd/N`, or a link to one; see `_own_descriptor`) is
    answered from the descriptor, because the writer writes to a duplicate of
    it (#446): `EBADF` naming the path if it is not open or not open for
    writing, which covers a directory. See `_check_own_descriptor`. Another
    process's `/proc/<pid>/fd/N` is checked as given, not resolved, because
    the writer opens it as given (#444). Neither asks about a parent.

    Two cases this check passes and the write then fails. A terminal device
    such as `/dev/tty` in a process with no controlling terminal: it is a
    writable character device to `stat` and `access`, and only the open reports
    `ENXIO`. Predicting that means opening the device, which this check does
    not do for any target. And a descriptor that is open for writing but whose
    write fails anyway, such as a pipe whose reader has gone (`EPIPE`): only a
    write finds that out.
    """
    given = Path(path)
    own_fd = _own_descriptor(given)
    if own_fd is not None:
        _check_own_descriptor(own_fd, given)
        return
    if _is_descriptor_alias(given):
        mode = os.stat(given).st_mode
        if not os.access(given, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(given))
        if stat.S_ISDIR(mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(given))
        if stat.S_ISSOCK(mode) and _DESCRIPTOR_PATH_REOPENS:
            raise _socket_open_error(given)
        return
    target = _resolve_symlinked_target(given)
    if _is_non_regular_target(target):
        if stat.S_ISSOCK(os.stat(target).st_mode):
            raise _socket_open_error(target)
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
        return
    _refuse_unwritable_target(target)
    with contextlib.suppress(FileNotFoundError):
        if stat.S_ISDIR(os.stat(target).st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(target))
    ancestor = target.parent
    while True:
        try:
            mode = os.stat(ancestor).st_mode
            break
        except FileNotFoundError:
            if ancestor.parent == ancestor:
                raise
            ancestor = ancestor.parent
    if not stat.S_ISDIR(mode):
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(ancestor))
    if not os.access(ancestor, os.W_OK | os.X_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(ancestor))


def atomic_write_text(path: str | Path, text: str) -> None:
    # Write to a sibling temp file in the destination's parent
    # directory, fsync, then `os.replace` (atomic on POSIX within the
    # same filesystem). Same-directory placement guarantees same
    # filesystem so the rename cannot fall back to a copy. On any
    # exception between the temp write and the rename, the temp is
    # unlinked.
    #
    # A read-only existing target is refused, as `Path.write_text` refuses it,
    # instead of being renamed over (#432). See `_refuse_unwritable_target`.
    #
    # Target kinds, after the symlink resolve: a missing path or a regular
    # file takes the temp+rename path; a directory is refused by the rename;
    # an existing device, FIFO or socket is written straight through, as
    # `Path.write_text` writes it, with no temp file, rename, fsync or chmod
    # (#439). Atomicity has no meaning for those, and a rename would replace
    # the node with a regular file. An `OSError` from the open or the write
    # propagates like every other one from this function.
    #
    # A descriptor alias (`/dev/stdout`, `/dev/fd/N`, `/proc/self/fd/N`, or a
    # link to one) is decided first, on the path as given (#444). After the
    # resolve it can look like a regular file (stdout redirected to one) or
    # like a path that does not exist (a Linux pipe), and temp+rename is wrong
    # for both.
    #
    # One that names a descriptor of THIS process is written to a duplicate of
    # that descriptor, after flushing `sys.stdout` and `sys.stderr` (#446). So
    # `--out /dev/stdout` puts the text after what the process already
    # printed, for `> file`, `>> file` and a pipe, on Linux and macOS alike.
    # See `_write_own_descriptor`. Another process's `/proc/<pid>/fd/N` cannot
    # be duplicated and is opened as given.
    given = Path(path)
    own_fd = _own_descriptor(given)
    if own_fd is not None:
        _write_own_descriptor(own_fd, given, text)
        return
    if _is_descriptor_alias(given):
        with open(given, "w", encoding="utf-8") as out:
            out.write(text)
        return
    target = _resolve_symlinked_target(given)
    if _is_non_regular_target(target):
        with open(target, "w", encoding="utf-8") as out:
            out.write(text)
        return
    _refuse_unwritable_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_path = _open_temp(target)
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        # An overwrite keeps the existing file's mode, as `write_text` did:
        # without this the rename would swap a 0644 target for a temp created
        # at `0o666 & ~umask` (#247). A missing target is the new-file case.
        with contextlib.suppress(FileNotFoundError):
            os.chmod(tmp_path, stat.S_IMODE(os.stat(target).st_mode))
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()


class _DiscardingStream(io.TextIOBase):
    """A text stream that accepts every write and keeps none of it."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


@contextlib.contextmanager
def standing_in_for_a_missing_stderr() -> Iterator[None]:
    """Give the block a stderr to write to when the process has none (#467).

    Python sets `sys.stderr` to `None` when descriptor 2 is closed at start-up
    (`2>&-`, some cron wrappers and daemons). `print(..., file=None)` writes to
    stdout, and that is how every diagnostic in `evals/run_eval.py` and under
    `scripts/` is printed, argparse's usage text included. Measured here:
    `bench_reranker.py --k 0 --output json 2>&-` put the usage block on the
    stream the JSON is read from, `bench_streaming.py --out <unwritable>`
    appended its `::error::` line to the phase table, and a running
    `telemetry_dashboard.py` printed its `serving` line and the traceback of
    every request that failed to stdout. Handled around the whole of an entry
    point's `main`, so a stderr write added later is covered without anyone
    remembering to guard it, and for a server it covers the handler threads for
    as long as `serve_forever` runs.

    Two things are put in place for the block, and both are undone when it
    ends, so a program that calls `main([...])` in process finds `sys.stderr`
    and descriptor 2 as it left them:

    - `sys.stderr`, when it is `None`, is a stream that discards what it is
      given. With no stderr there is nowhere to deliver a diagnostic; stdout,
      the files written and the exit code are what they would have been.
    - Descriptor 2, when it is closed, is opened on the null device. The
      operating system hands out the lowest free number, so the next thing
      opened was given descriptor 2: measured for the temp file
      `atomic_write_text` creates behind `bench_streaming.py --out` and each
      `run_eval.py` results JSON, and for the dashboard's listening socket.
      Anything writing to descriptor 2 by number (C code, `faulthandler`)
      would have written into that file. A child process inherits it too:
      the SSE server and the `curl` that `capture_demo.py --launch-server`
      starts were handed a closed descriptor 2, and now get the null device.
      It also makes `--out /dev/stderr` the discard it is under
      `2>/dev/null`. If the null device cannot be opened the block runs
      without it.

    A stderr that exists is left alone, whatever it is. So is a descriptor 2
    that is open, even when `sys.stderr` is `None`. Usable as a decorator.
    Files opened while modules are imported, before `main` is called, are
    outside the block.
    """
    occupied = _occupy_closed_descriptor_2()
    replaced = sys.stderr is None
    if replaced:
        sys.stderr = _DiscardingStream()
    try:
        yield
    finally:
        if replaced:
            sys.stderr = None
        if occupied is not None:
            _release_descriptor_2(occupied)


_STDERR_FD = 2


def _occupy_closed_descriptor_2() -> tuple[int, int] | None:
    """Open the null device on descriptor 2 if it is closed.

    Returns the `(st_dev, st_ino)` of what was opened, or `None` if
    descriptor 2 was already open or the null device could not be put there.
    """
    try:
        os.fstat(_STDERR_FD)
    except OSError as e:
        if e.errno != errno.EBADF:
            return None
    else:
        return None
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return None
    try:
        if fd != _STDERR_FD:
            # Descriptor 0 or 1 was closed as well and `os.open` returned that
            # one; `dup2` leaves the copy inheritable, as a stderr is.
            try:
                os.dup2(fd, _STDERR_FD)
            finally:
                os.close(fd)
        else:
            os.set_inheritable(_STDERR_FD, True)
        st = os.fstat(_STDERR_FD)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _release_descriptor_2(occupied: tuple[int, int]) -> None:
    """Close descriptor 2 again if it is still what `_occupy_closed_descriptor_2` opened.

    The block may have pointed descriptor 2 somewhere else in the meantime;
    that descriptor is not this function's to close.
    """
    try:
        st = os.fstat(_STDERR_FD)
    except OSError:
        return
    if (st.st_dev, st.st_ino) == occupied:
        with contextlib.suppress(OSError):
            os.close(_STDERR_FD)


def copy_json_value(value: Any) -> Any:
    """Copy a JSON value deeply over *containers*, leaving everything else alone.

    The copy a frozen record needs for a free-form JSON field, and the one
    ``dict(...)`` is not (#227).

    ``frozen=True`` prevents *rebinding* an attribute. It says nothing about the
    object the attribute points at, so a ``dict`` field on a frozen record is
    editable in place through any reference the caller still holds, with no
    ``FrozenInstanceError`` anywhere, because nothing is ever rebound. All five
    of this package's frozen records with a container field were in that state:
    ``Citation.metadata``, ``Candidate.metadata``, ``ScoredCandidate.metadata``,
    ``StreamEvent.payload`` and ``CostRecord.per_phase_ms``.

    **Not ``dict(...)``, which is the trap this function exists to avoid.** The
    defect *is* a shallow copy relationship, so a fix that re-spells one would
    pass any arm that only asks "was it copied at all". ``metadata`` is declared
    ``dict[str, Any]``; ``Any`` proves nothing about the values, and a nested
    ``dict`` under a shallow copy is still the caller's.

    **Deep over containers rather than ``copy.deepcopy``**, on purpose. The
    contract on these fields is JSON, and every non-container JSON value --
    ``str``, ``int``, ``float``, ``bool``, ``None`` -- is already immutable, so
    copying them buys nothing. ``deepcopy`` would additionally recurse into
    whatever a direct constructor happened to store there, changing the failure
    mode for out-of-contract input (a ``deepcopy`` of an open file handle
    raises, at a boundary whose job is to copy metadata) without making any
    in-contract case safer.

    **The container set is derived, not listed, and that is the D-023 amendment
    to D-022.** The rule is two questions per kind, and a *list* of kinds got the
    second one wrong:

    ==========  ===============  =======================  ====================
    kind        mutable itself?  can reach a mutable?     action
    ==========  ===============  =======================  ====================
    ``dict``    yes              yes                      rebuild and walk
    ``list``    yes              yes                      rebuild and walk
    ``tuple``   **no**           **yes**                  walk, then freeze
    ``set``     yes              **no**                   rebuild, do not walk
    frozenset   no               no                       return unchanged
    ==========  ===============  =======================  ====================

    D-022 walked the two kinds that answer *yes* to both and missed both
    diagonals. An **immutable container can still reach a mutable one** -- that
    is the whole of the ``tuple`` case, and a rule phrased as "copy the mutable
    containers" cannot express it. A ``set`` is the mirror: mutable, so sharing
    it is the defect, but every element is hashable and therefore no mutable
    container is reachable *through* it, so one level is the whole depth.
    ``frozenset`` answers no twice and is returned as-is.

    **The reason D-022 gave for excluding ``tuple`` was a cost this package
    already pays.** It priced the loss of a ``namedtuple``'s class, citing
    ``llm-eval-harness``' D-027 -- and then observed, in the same paragraph, that
    "this package's write seam is *lenient* where that one is strict:
    ``_json_safe`` coerces a tuple to a JSON array rather than refusing the
    record". Both halves are true. The leniency is what makes the limitation
    *reachable*, and it is the same leniency that makes the price *zero*:
    ``streaming._new_container`` has been flattening every tuple to a list all
    along, under the comment ``# tuple -> list, matching what json.dumps does
    anyway``. A ``namedtuple``'s class is gone before any consumer sees the
    payload. Measured: ``namedtuple("P", "x y")(1, 2)`` reaches the wire as
    ``[1, 2]``, compares equal to ``(1, 2)``, and produces byte-identical
    ``json.dumps`` output -- which is exactly the test the next paragraph already
    applies to a ``dict`` subclass.

    The harm was D-022's own headline, through the kind it skipped: a
    ``StreamEvent`` built with ``payload={"k": ("a", inner_list)}`` published one
    SSE frame, and appending to ``inner_list`` afterwards changed the frame of an
    event that had already been yielded.

    **A copy may not walk fewer kinds than the seam it feeds.** That is the
    invariant ``tests/test_frozen_record_metadata_aliasing.py`` now derives from
    both functions' ASTs, rather than pinning either list by hand. The
    immutability claim is void on exactly the difference between the two sets,
    and a hand-written list is how a one-kind difference survived.

    A ``dict`` or ``list`` **subclass** is normalised to its base type. Both
    compare equal to their base and serialize to identical JSON, so nothing a
    caller can observe through this package changes. Rebuilding via
    ``type(value)(...)`` would preserve the class for the well-behaved ones and
    raise for any subclass with a different ``__init__`` signature -- a strictly
    worse trade at a boundary whose contract is JSON.

    **Iterative, with a memo, and that is not a style choice.** The recursive
    one-liner is what this function was first written as, and this package's own
    ``tests/test_sse_frame_totality.py`` went **8 red** on it: a payload nested
    3000 levels deep raised ``RecursionError``, and a *circular* payload
    recursed forever. ``streaming._json_safe`` had already been rewritten
    iteratively for exactly this, and its docstring says why -- a helper added
    to guarantee frame validity must not blow the stack before ``json.dumps``
    is reached. Putting a recursive copy at ``StreamEvent.__post_init__`` would
    have reintroduced that on the seam ``_json_safe`` protects, one call
    earlier.

    A cycle is **preserved**, not replaced with a marker. This is a copier, not
    a sanitizer: the result is isomorphic to the input, so ``_json_safe`` still
    sees the back-reference and still names it ``<circular reference>`` on the
    wire, and ``_MAX_DEPTH`` still truncates at the same boundary. Replacing it
    here would move a wire-format decision into a record constructor.

    **A tuple is built as a list and frozen at the end, and a cycle is why that
    is the only order that works.** A ``dict`` or ``list`` copy is a shell filled
    in place, which is what lets the memo close a cycle -- the shell exists
    before its contents do. A tuple cannot be filled in place, so it is walked
    into a list shell and converted afterwards, in **reverse discovery order**: a
    tuple nested directly inside another is always discovered later, so every
    child is already final when its parent freezes. The slots pointing at each
    shell are recorded so its parents learn the final object.

    That handles a cycle *through* a tuple, which is reachable --
    ``a = []; t = (a,); a.append(t)`` -- even though a tuple can never close one
    by itself, because a tuple cannot contain an object that did not already
    exist. The mutable link in such a cycle is what makes the patch possible:
    ``copy_json_value(a)`` returns ``r`` with ``r[0] == (r,)`` and
    ``r[0][0] is r``. The freeze pass is a flat loop over a list, so the
    ``RecursionError`` the iterative walk exists to avoid is not reintroduced.

    Duplicated from ``llm-eval-harness``' ``eval_harness/io_utils.py`` rather
    than shared, for the reason D-021 already records for ``comparison.py``:
    the two are separate distributions with no dependency between them. Note
    that the sibling there **is** recursive; it is fed ``json.loads`` output,
    which cannot contain a cycle, but ``Example`` is exported and constructible
    directly (``llm-eval-harness#259``).
    """
    # A `set` is mutable, so sharing it is the defect -- but every element is
    # hashable, so no mutable container is reachable through it and one level is
    # the whole depth. A `frozenset` answers no to both questions and falls
    # through to the identity return below, as does any non-container.
    # `isinstance(frozenset(), set)` is False: the two are siblings, not
    # subclasses, so this branch does not catch it by accident.
    if isinstance(value, set):
        return set(value)
    if not isinstance(value, (dict, list, tuple)):
        return value
    root: Any = {} if isinstance(value, dict) else []
    # id(src) -> its copy. Two jobs: it terminates on a cycle, and it preserves
    # the input's *sharing* structure, so two fields pointing at one dict still
    # point at one dict afterwards -- a fresh one.
    memo: dict[int, Any] = {id(value): root}
    # Every source container stays referenced while the walk runs, so CPython
    # cannot recycle an `id` out from under `memo`.
    keep: list[Any] = [value]
    stack: list[tuple[Any, Any]] = [(value, root)]
    # List shells standing in for tuples, in discovery order, and every
    # `(container, key)` slot holding each one. See the docstring: a tuple cannot
    # be filled in place, so it is frozen after the walk, children first.
    tuple_shells: list[Any] = [root] if isinstance(value, tuple) else []
    slots: dict[int, list[tuple[Any, Any]]] = {}
    while stack:
        src, dst = stack.pop()
        items = src.items() if isinstance(src, dict) else enumerate(src)
        for key, child in items:
            copied: Any
            if isinstance(child, set):
                copied = set(child)
            elif isinstance(child, (dict, list, tuple)):
                copied = memo.get(id(child))
                if copied is None:
                    copied = {} if isinstance(child, dict) else []
                    memo[id(child)] = copied
                    keep.append(child)
                    stack.append((child, copied))
                    if isinstance(child, tuple):
                        tuple_shells.append(copied)
                if isinstance(child, tuple):
                    # Recorded on every *reference*, not only on discovery: a
                    # tuple reached twice has two slots to patch, and the memo
                    # hit above is exactly the second one.
                    slots.setdefault(id(copied), []).append((dst, key))
            else:
                copied = child
            if isinstance(dst, dict):
                dst[key] = copied
            else:
                dst.append(copied)
    for shell in reversed(tuple_shells):
        frozen = tuple(shell)
        for container, key in slots.get(id(shell), ()):
            # `container` may itself be an unfrozen tuple shell; it is still a
            # list at this point, and it freezes later with the final value in
            # place. Subscript assignment works for both a dict key and a list
            # index, and the index is the key because children were appended in
            # `enumerate` order.
            container[key] = frozen
        if shell is root:
            root = frozen
    return root


def refuse_bare_string(name: str, value: Any) -> None:
    """Raise `ValueError` if `value` is a bare `str`/`bytes` (#253).

    For a parameter that takes a collection of ids. A `str` *is* a
    `Sequence[str]` and an `Iterable[str]`, so the annotation admits it, mypy
    accepts it, and `list("doc-7")` is five well-formed ids -- nothing after the
    coercion can tell. Only the bare-string shape is refused; every other
    collection behaves exactly as before.
    """
    if isinstance(value, (str, bytes, bytearray)):
        fix = f"pass [{value!r}]" if isinstance(value, str) else "decode it to str ids first"
        raise ValueError(
            f"{name} must be a sequence of ids, not a bare {type(value).__name__}: "
            f"{value!r} would be split into its characters -- {fix}"
        )


def _past_float_range(value: object) -> bool:
    """True for an ``int`` that ``float()`` cannot convert (#395).

    ``math.isfinite`` converts an ``int`` to ``float`` first, so ``10**400``
    escaped every finiteness guard as a raw ``OverflowError`` naming no field.
    Ask this BEFORE ``isfinite``. These sites never bind to SQLite, so the bound
    is float range, not ``telemetry._check_sqlite_int_range``'s int64;
    ``2**1023`` passes. Lives here, not in ``telemetry``, so ``streaming``,
    ``reranker`` and ``db`` share it without an import cycle (#396).
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    try:
        float(value)
    except OverflowError:
        return True
    return False


def _describe_number(value: object) -> str:
    """*value* for a message; a past-float-range int is named by its size (#395).

    Past 4300 digits ``str()`` itself raises, and the message would lose the
    field name -- the same reason ``telemetry._check_sqlite_int_range`` does this (#392).
    """
    if isinstance(value, int) and _past_float_range(value):
        return f"an int of {value.bit_length()} bits"
    return repr(value)
