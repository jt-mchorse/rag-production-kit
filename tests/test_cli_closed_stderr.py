"""With no stderr, diagnostics are dropped and nothing else changes (#467).

Python sets `sys.stderr` to `None` when descriptor 2 is closed at start-up
(`2>&-`). `print(..., file=None)` then writes to stdout, which is how every
diagnostic in `evals/run_eval.py` and under `scripts/` is printed, argparse's
usage text included: an error line or a usage block ended up in the stream a
wrapper keeps as the artifact.

Each child-process row runs one command twice, once with descriptor 2 on the
null device and once with descriptor 2 really closed, and compares the two
stdouts, the two `--out` files and the two exit codes. `subprocess` has no way
to say "closed" for a standard stream, so the child closes descriptor 2 itself
between `fork` and `exec`.

The entry points are `evals/run_eval.py`, the five files under `scripts/` and
`demo/streaming/server.py` (`python -m demo.streaming.server`). The package has
no console script and no `__main__` module.
"""

from __future__ import annotations

import http.client
import importlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import pytest

from rag_kit import io_utils

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_TIMEOUT_S = 300.0
_SCRIPTS = _REPO_ROOT / "scripts"
_BENCH_STREAMING = [sys.executable, str(_SCRIPTS / "bench_streaming.py")]
_BENCH_RERANKER = [sys.executable, str(_SCRIPTS / "bench_reranker.py")]
_BENCH_REWRITER = [sys.executable, str(_SCRIPTS / "bench_rewriter.py")]
_CAPTURE_DEMO = [sys.executable, str(_SCRIPTS / "capture_demo.py")]
_DASHBOARD = [sys.executable, str(_SCRIPTS / "telemetry_dashboard.py")]
_RUN_EVAL = [sys.executable, str(_REPO_ROOT / "evals" / "run_eval.py")]

# Every module with a `main` an operator can start, by import name.
ENTRY_POINTS = (
    "evals.run_eval",
    "scripts.bench_reranker",
    "scripts.bench_rewriter",
    "scripts.bench_streaming",
    "scripts.capture_demo",
    "scripts.telemetry_dashboard",
    "demo.streaming.server",
)

child_process = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")


def _close_descriptors(*fds: int) -> None:
    for fd in fds:
        os.close(fd)


def _env() -> dict[str, str]:
    """The child imports this checkout whatever is installed: `PYTHONPATH` is absolute."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), env.get("PYTHONPATH", "")])
    return env


def _run(
    argv: list[str],
    *,
    closed: tuple[int, ...] = (),
    stderr: int = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[bytes]:
    """Run *argv*; the descriptors in *closed* are closed in the child before it starts."""
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=stderr,
        timeout=_TIMEOUT_S,
        cwd=str(_REPO_ROOT),
        env=_env(),
        check=False,
        preexec_fn=(lambda: _close_descriptors(*closed)) if closed else None,
    )


def _under_a_file(directory: Path) -> Path:
    """A path below a regular file: nothing can be created there (`ENOTDIR`)."""
    blocker = directory / "a-file"
    blocker.write_text("not a directory\n", encoding="utf-8")
    return blocker / "under"


# A row builds its command from a scratch directory shared by its two runs
# (so an error message naming a path is the same text in both) and a directory
# per run for anything the command writes.
Build = Callable[[Path, Path], list[str]]  # (shared directory, output directory) -> argv

# name -> (argv builder, exit code, whether the command writes anything to stdout)
CASES: dict[str, tuple[Build, int, bool]] = {
    # --- the six rows of the issue's table ---
    "bench-streaming-unwritable-out": (
        lambda src, out: [
            *_BENCH_STREAMING,
            "--n",
            "3",
            "--out",
            str(_under_a_file(src) / "x.json"),
        ],
        2,
        True,
    ),
    "bench-reranker-bad-k-json": (
        lambda src, out: [*_BENCH_RERANKER, "--k", "0", "--output", "json"],
        2,
        False,
    ),
    "bench-rewriter-bad-k-json": (
        lambda src, out: [*_BENCH_REWRITER, "--k", "0", "--output", "json"],
        2,
        False,
    ),
    "run-eval-unknown-suite": (lambda src, out: [*_RUN_EVAL, "--suite", "nosuch"], 2, False),
    "run-eval-post-comment-without-repo": (
        lambda src, out: [*_RUN_EVAL, "--post-comment"],
        2,
        False,
    ),
    "dashboard-unusable-db": (
        lambda src, out: [
            *_DASHBOARD,
            "--db",
            str(_under_a_file(src) / "x.db"),
            "--seed",
            "3",
            "--port",
            "0",
        ],
        2,
        False,
    ),
    # --- the other error paths of each entry point ---
    "bench-streaming-bad-n": (lambda src, out: [*_BENCH_STREAMING, "--n", "0"], 2, False),
    "bench-streaming-out-dev-stderr": (
        lambda src, out: [*_BENCH_STREAMING, "--n", "3", "--out", "/dev/stderr"],
        0,
        True,
    ),
    "bench-reranker-too-few-candidates": (
        lambda src, out: [*_BENCH_RERANKER, "--candidates", "0"],
        2,
        False,
    ),
    "run-eval-write-baselines-with-post-comment": (
        lambda src, out: [*_RUN_EVAL, "--write-baselines", "--post-comment"],
        2,
        False,
    ),
    "run-eval-unknown-flag": (lambda src, out: [*_RUN_EVAL, "--bogus"], 2, False),
    "dashboard-port-out-of-range": (lambda src, out: [*_DASHBOARD, "--port", "99999"], 2, False),
    "dashboard-unresolvable-host": (
        lambda src, out: [*_DASHBOARD, "--host", "not a host", "--port", "0"],
        2,
        False,
    ),
    "capture-demo-negative-pause": (
        lambda src, out: [*_CAPTURE_DEMO, "--pause-seconds", "-1"],
        2,
        False,
    ),
    "capture-demo-empty-query": (lambda src, out: [*_CAPTURE_DEMO, "--query", ""], 2, False),
    # --- runs that write nothing to stderr ---
    "bench-streaming-out-file": (
        lambda src, out: [*_BENCH_STREAMING, "--n", "3", "--out", str(out / "x.json")],
        0,
        True,
    ),
    "bench-streaming-help": (lambda src, out: [*_BENCH_STREAMING, "--help"], 0, True),
    "bench-reranker-json": (lambda src, out: [*_BENCH_RERANKER, "--output", "json"], 0, True),
    "bench-rewriter-json": (lambda src, out: [*_BENCH_REWRITER, "--output", "json"], 0, True),
    "capture-demo-no-pause": (lambda src, out: [*_CAPTURE_DEMO, "--pause-seconds", "0"], 0, True),
}

# Rows that were already the same before the fix: they write nothing to stderr.
# They pin that the fix leaves an ordinary run alone.
CONTROLS = {
    "bench-streaming-out-file",
    "bench-streaming-help",
    "bench-reranker-json",
    "bench-rewriter-json",
    "capture-demo-no-pause",
}

# Rows whose stdout or `--out` file carries measured times. Two runs of one of
# these never agree byte for byte, so every number is blanked and runs of
# spaces (column padding around a number) are collapsed before comparing.
TIMED = {
    "bench-streaming-unwritable-out",
    "bench-streaming-out-dev-stderr",
    "bench-streaming-out-file",
    "bench-rewriter-json",
    "capture-demo-no-pause",
}


def _shape(data: bytes) -> bytes:
    return re.sub(rb" +", b" ", re.sub(rb"\d+(\.\d+)?", b"N", data))


def _files(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


@child_process
def test_the_child_really_starts_without_a_stderr() -> None:
    """The helper is what every row rests on: check it does what it says."""
    program = "import os, sys\nprint(sys.stderr is None)\nos.fstat(2)\n"
    with_stderr = _run([sys.executable, "-c", program])
    without = _run([sys.executable, "-c", program], closed=(2,))
    assert (with_stderr.stdout, with_stderr.returncode) == (b"False\n", 0)
    assert without.stdout == b"True\n"
    assert without.returncode == 1  # `os.fstat(2)` raised: the descriptor is closed


def test_the_controls_and_the_timed_rows_are_rows_of_the_table() -> None:
    assert set(CASES) > CONTROLS
    assert set(CASES) > TIMED


@child_process
@pytest.mark.parametrize("name", sorted(CASES))
def test_stdout_files_and_exit_code_are_the_same_with_no_stderr(name: str, tmp_path: Path) -> None:
    build, code, writes_stdout = CASES[name]
    src, out_with, out_without = tmp_path / "src", tmp_path / "with", tmp_path / "without"
    for directory in (src, out_with, out_without):
        directory.mkdir()
    with_stderr = _run(build(src, out_with))
    without = _run(build(src, out_without), closed=(2,))
    assert with_stderr.returncode == code
    assert bool(with_stderr.stdout) is writes_stdout
    assert without.returncode == code
    files_with, files_without = _files(out_with), _files(out_without)
    if name in TIMED:
        assert _shape(without.stdout) == _shape(with_stderr.stdout)
        assert sorted(files_without) == sorted(files_with)
        for path, data in files_with.items():
            assert _shape(files_without[path]) == _shape(data)
            assert sorted(json.loads(files_without[path])) == sorted(json.loads(data))
    else:
        assert without.stdout == with_stderr.stdout
        assert files_without == files_with


@child_process
def test_the_diagnostics_still_reach_a_stderr_that_exists(tmp_path: Path) -> None:
    """Control: the lines are dropped only when there is nowhere to send them."""
    usage = _run([*_BENCH_RERANKER, "--k", "0", "--output", "json"], stderr=subprocess.PIPE)
    assert usage.stderr.startswith(b"usage: ")
    unknown = _run([*_RUN_EVAL, "--suite", "nosuch"], stderr=subprocess.PIPE)
    assert unknown.stderr.startswith(b"--suite 'nosuch': unknown suite.")
    assert unknown.stderr.count(b"\n") == 1
    unwritable = _run(
        [*_BENCH_STREAMING, "--n", "3", "--out", str(_under_a_file(tmp_path) / "x.json")],
        stderr=subprocess.PIPE,
    )
    assert unwritable.stderr.startswith(b"::error::failed to write ")
    assert unwritable.stderr.count(b"\n") == 1
    db = _run(
        [*_DASHBOARD, "--db", str(_under_a_file(tmp_path) / "x.db"), "--port", "0"],
        stderr=subprocess.PIPE,
    )
    assert db.stderr.startswith(b"::error::--db ")


# --- a running dashboard: the stand-in has to last as long as `serve_forever` ---


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _get(port: int, path: str) -> int | str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
            response.read()
            return int(response.status)
    except urllib.error.HTTPError as e:
        return int(e.code)
    except (OSError, http.client.HTTPException) as e:
        return type(e).__name__


def _serve_and_request(tmp_path: Path, *, closed: tuple[int, ...]) -> tuple[bytes, int, list]:
    """Start the dashboard, make requests that succeed and requests that fail, stop it.

    Returns its stdout, its exit code and what each request got. The store's
    directory is removed under the running server, so the last two requests
    raise in a handler thread and `socketserver` reports the traceback to
    `sys.stderr` from that thread. With no stderr the banner cannot be read to
    learn the port, so one is picked first.
    """
    store = tmp_path / "store"
    store.mkdir()
    port = _free_port()
    stdout_path = tmp_path / "stdout.bin"
    with open(stdout_path, "wb") as stdout:
        proc = subprocess.Popen(
            [*_DASHBOARD, "--db", str(store / "t.db"), "--seed", "3", "--port", str(port)],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.DEVNULL,
            cwd=str(_REPO_ROOT),
            env=_env(),
            preexec_fn=(lambda: _close_descriptors(*closed)) if closed else None,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                    break
                except OSError:
                    time.sleep(0.05)
            got = [_get(port, "/"), _get(port, "/api/last_24h"), _get(port, "/nope")]
            shutil.rmtree(store)
            got += [_get(port, "/"), _get(port, "/api/last_24h")]
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
    shutil.rmtree(tmp_path / "store", ignore_errors=True)
    return stdout_path.read_bytes(), code, got


@child_process
def test_a_running_dashboard_writes_nothing_to_stdout_with_no_stderr(tmp_path: Path) -> None:
    """Measured before the fix: the `seeded` and `serving` lines, then a traceback per failed request."""
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()
    with_stderr = _serve_and_request(tmp_path / "with", closed=())
    without = _serve_and_request(tmp_path / "without", closed=(2,))
    stdout, code, got = without
    assert got[:3] == [200, 200, 404]
    # The two requests after the store went away were dropped, not answered.
    assert all(isinstance(result, str) for result in got[3:])
    assert stdout == b""
    assert code == 0
    assert without == with_stderr


# Runs a server entry point's `main` in a child with `serve_forever` replaced
# by a report of what the serving loop would have found: the descriptor of the
# listening socket, what descriptor 2 is, and what `sys.stderr` is.
SERVER_PROGRAM = """
import json, os, sys
import http.server

seen = {}


def report(self, *args, **kwargs):
    seen["listening_on"] = self.fileno()
    try:
        seen["descriptor_2"] = (
            "null device" if os.path.samestat(os.fstat(2), os.stat(os.devnull)) else "other"
        )
    except OSError:
        seen["descriptor_2"] = "closed"
    seen["stderr"] = type(sys.stderr).__name__


http.server.ThreadingHTTPServer.serve_forever = report
if sys.argv[1] == "dashboard":
    from scripts.telemetry_dashboard import main

    seen["code"] = main(["--db", sys.argv[2], "--port", "0"])
else:
    from demo.streaming.server import main

    seen["code"] = main(port=0)
seen["stderr_after"] = type(sys.stderr).__name__
print(json.dumps(seen))
"""


@child_process
@pytest.mark.parametrize("which", ["dashboard", "demo-server"])
def test_a_server_serves_with_a_stderr_and_its_socket_is_not_descriptor_2(
    which: str, tmp_path: Path
) -> None:
    """Measured before the fix: the listening socket was descriptor 2 and `sys.stderr` was `None`."""
    argv = [sys.executable, "-c", SERVER_PROGRAM, which, str(tmp_path / "t.db")]
    done = _run(argv, closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["listening_on"] != 2
    assert seen["descriptor_2"] == "null device"
    assert seen["stderr"] == "_DiscardingStream"
    assert seen["stderr_after"] == "NoneType"  # put back once `main` has returned
    # Control: with a stderr, the same program finds the stream it started with.
    seen = json.loads(_run(argv).stdout.splitlines()[-1])
    assert (seen["stderr"], seen["stderr_after"]) == ("TextIOWrapper", "TextIOWrapper")


# --- descriptor 2 is not handed to a file the command opens, or left closed for a child ---

DESCRIPTOR_PROGRAM = """
import json, os, sys, tempfile
from rag_kit import io_utils

seen = {}


def is_null_device(fd):
    try:
        return os.path.samestat(os.fstat(fd), os.stat(os.devnull))
    except OSError:
        return None  # closed


@io_utils.standing_in_for_a_missing_stderr()
def body():
    with tempfile.TemporaryFile() as opened:
        seen["opened_on"] = opened.fileno()
    seen["during"] = is_null_device(2)
    seen["inheritable_during"] = os.get_inheritable(2)
    seen["stderr_during"] = type(sys.stderr).__name__
    sys.stderr.write("dropped")
    sys.stderr.flush()
    return 7


seen["code"] = body()
seen["after"] = is_null_device(2)
seen["stderr_after"] = type(sys.stderr).__name__
seen["stdin_after"] = is_null_device(0)
print(json.dumps(seen))
"""


@child_process
def test_a_closed_descriptor_2_is_on_the_null_device_while_the_block_runs() -> None:
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(2,))
    seen = json.loads(done.stdout)
    assert seen["opened_on"] != 2
    assert seen["during"] is True
    assert seen["inheritable_during"] is True  # a child process gets a stderr too
    assert seen["stderr_during"] == "_DiscardingStream"
    assert seen["code"] == 7
    # ...and both are put back, for a program that calls `main` in process.
    assert seen["after"] is None
    assert seen["stderr_after"] == "NoneType"


@child_process
def test_closed_descriptors_0_and_2_leave_0_closed_afterwards() -> None:
    """`os.open` returns 0 here, so the null device is moved to 2 and 0 is closed again."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(0, 2))
    seen = json.loads(done.stdout)
    assert seen["during"] is True
    assert seen["opened_on"] == 0  # still the lowest free number, and not 2
    assert (seen["after"], seen["stdin_after"]) == (None, None)


@child_process
def test_an_open_descriptor_2_is_left_alone() -> None:
    """Control: a stderr that exists is not replaced by anything."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM])
    seen = json.loads(done.stdout)
    assert seen["stderr_during"] == seen["stderr_after"] == "TextIOWrapper"
    assert (seen["during"], seen["after"]) == (True, True)  # `_run` put it on the null device


REPOINTED_PROGRAM = """
import os, sys
from rag_kit import io_utils


@io_utils.standing_in_for_a_missing_stderr()
def body():
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o600)
    os.dup2(fd, 2)
    os.close(fd)
    return 0


body()
print(os.path.samestat(os.fstat(2), os.stat(sys.argv[1])))
"""


@child_process
def test_a_descriptor_2_the_block_pointed_elsewhere_is_not_closed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.log"
    done = _run([sys.executable, "-c", REPOINTED_PROGRAM, str(target)], closed=(2,))
    assert done.stdout == b"True\n"


# Runs an entry point's `main` in a child and reports every path `os.open`
# returned descriptor 2 for. `atomic_write_text` creates its temp file with
# `os.open`, so an output file that lands on descriptor 2 is listed.
RECORDING_PROGRAM = """
import json, os, sys
from pathlib import Path

on_descriptor_2 = []
real_open = os.open


def recording_open(path, *args, **kwargs):
    fd = real_open(path, *args, **kwargs)
    if fd == 2:
        on_descriptor_2.append(os.fspath(path))
    return fd


os.open = recording_open
if sys.argv[1] == "bench_streaming":
    from scripts.bench_streaming import main

    code = main(["--n", "3", "--out", sys.argv[2]])
else:
    from evals import run_eval

    run_eval.CURRENT_DIR = Path(sys.argv[2])
    code = run_eval.main([])
print(json.dumps({"code": code, "on_descriptor_2": on_descriptor_2, "devnull": os.devnull}))
"""


@child_process
def test_the_bench_streaming_out_temp_file_is_not_opened_on_descriptor_2(tmp_path: Path) -> None:
    """Measured before the fix: `.x.json.<random>.tmp` was descriptor 2."""
    out = tmp_path / "x.json"
    done = _run([sys.executable, "-c", RECORDING_PROGRAM, "bench_streaming", str(out)], closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]
    assert set(json.loads(out.read_text(encoding="utf-8"))) >= {"retrieving", "total"}


@child_process
def test_no_run_eval_results_file_is_opened_on_descriptor_2(tmp_path: Path) -> None:
    """Measured before the fix: the temp file behind each of the three suite JSONs was descriptor 2."""
    current = tmp_path / "current"
    done = _run([sys.executable, "-c", RECORDING_PROGRAM, "run_eval", str(current)], closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]
    assert len(list(current.glob("*.json"))) == 3


# Runs `capture_demo.main(--launch-server)` with the argv of its two child
# commands (the SSE server and curl) replaced by a reporter. The `Popen`
# keyword arguments stay the script's own, so the reporter is handed the
# descriptors the real children would have been, and port 8765 is not bound.
CAPTURE_PROGRAM = """
import subprocess, sys

REPORT = '''
import os, sys
try:
    state = "null device" if os.path.samestat(os.fstat(2), os.stat(os.devnull)) else "other"
except OSError:
    state = "closed"
print(sys.argv[1] + "descriptor 2: " + state + "; sys.stderr: " + type(sys.stderr).__name__, flush=True)
'''
real_popen = subprocess.Popen


class Swapped(real_popen):
    def __init__(self, argv, *args, **kwargs):
        if "demo.streaming.server" in argv:
            tag = "streaming demo on http://reporter/ "
        else:
            tag = "[curl] "
        super().__init__([sys.executable, "-c", REPORT, tag], *args, **kwargs)


subprocess.Popen = Swapped
import scripts.capture_demo as capture_demo

code = capture_demo.main(
    [
        "--pause-seconds", "0", "--launch-server", "--no-open",
        "--skip-server-cheatsheet", "--skip-nextjs-cheatsheet",
    ]
)
print(f"code {code}")
"""


@child_process
def test_capture_demo_children_are_given_a_stderr() -> None:
    """Measured before the fix: both children had descriptor 2 closed and `sys.stderr` `None`."""
    if shutil.which("curl") is None:
        pytest.skip("capture_demo starts its second child only when curl is installed")
    done = _run([sys.executable, "-c", CAPTURE_PROGRAM], closed=(2,))
    lines = done.stdout.decode("utf-8").splitlines()
    assert lines[-1] == "code 0"
    state = "descriptor 2: null device; sys.stderr: TextIOWrapper"
    server = [line for line in lines if "streaming demo on http://reporter/" in line]
    curl = [line for line in lines if line.startswith("[curl] ")]
    assert len(server) == 1
    assert server[0].endswith(state)
    assert curl == [f"[curl] {state}"]


# --- in process: a caller of `main` whose `sys.stderr` is `None` ---


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_every_entry_point_main_is_wrapped(module: str) -> None:
    main = importlib.import_module(module).main
    # The wrapper is `contextlib`'s: it keeps the function it wraps.
    assert hasattr(main, "__wrapped__"), f"{module}.main is not decorated"
    assert main.__wrapped__.__name__ == "main"


def test_every_script_with_a_main_is_listed() -> None:
    """A script added later has to be added to `ENTRY_POINTS`, and so be wrapped."""
    found = {
        f"scripts.{path.stem}"
        for path in sorted(_SCRIPTS.glob("*.py"))
        if re.search(r"^def main\(", path.read_text(encoding="utf-8"), re.M)
    }
    assert found == {name for name in ENTRY_POINTS if name.startswith("scripts.")}


# module -> (argv, how it leaves: a returned code or argparse's `SystemExit`)
IN_PROCESS: dict[str, tuple[list[str], str]] = {
    "evals.run_eval": (["--suite", "nosuch"], "returns"),
    "scripts.bench_reranker": (["--candidates", "0"], "returns"),
    "scripts.bench_rewriter": (["--k", "0"], "exits"),
    "scripts.bench_streaming": (["--n", "0"], "exits"),
    "scripts.capture_demo": (["--pause-seconds", "-1"], "exits"),
    "scripts.telemetry_dashboard": (["--port", "99999"], "exits"),
}


@pytest.mark.parametrize("module", sorted(IN_PROCESS))
def test_main_in_process_keeps_its_diagnostic_off_stdout(
    module: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, leaves = IN_PROCESS[module]
    main = importlib.import_module(module).main
    monkeypatch.setattr(sys, "stderr", None)
    if leaves == "returns":
        code = main(argv)
    else:
        with pytest.raises(SystemExit) as raised:
            main(argv)
        code = raised.value.code
    assert sys.stderr is None  # the caller's own setting is put back, on either way out
    monkeypatch.undo()
    assert code == 2
    assert capsys.readouterr().out == ""


def test_an_existing_stderr_is_left_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: `main` writes to the stream the caller has, and leaves it there."""
    mine = io.StringIO()
    monkeypatch.setattr(sys, "stderr", mine)
    seen: list[object] = []

    @io_utils.standing_in_for_a_missing_stderr()
    def body() -> int:
        seen.append(sys.stderr)
        print("to stderr", file=sys.stderr)
        return 0

    assert body() == 0
    assert seen == [mine]
    assert sys.stderr is mine
    assert mine.getvalue() == "to stderr\n"


def test_a_block_inside_a_block_restores_once_at_the_outer_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with io_utils.standing_in_for_a_missing_stderr():
        with io_utils.standing_in_for_a_missing_stderr():
            pass
        assert sys.stderr is not None  # the inner block did not take it away
    assert sys.stderr is None
