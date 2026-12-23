"""Eval orchestrator: runs three metrics over the rag-qa-v0.1 golden set
and writes one ``RunResult``-shape JSON per metric.

Hermetic by design: an in-memory token-overlap retriever stands in for
real pgvector retrieval so the workflow runs with zero external services.
There is no real-PG / real-LLM backend: nothing here reads an API key, a
database URL or a backend switch, so every run is this fixture (#414).

Three suites, one JSON per:

- ``faithfulness``:  per-row 1.0 iff the generator output is a
  ``GeneratedAnswer`` whose ``enforce_citations`` already validated, else
  0.0 (a ``Refusal`` or a citation-error response).
- ``recall_at_5``:   per-row *fractional* recall@k (the standard
  definition): the fraction of the example's
  ``provenance.gold_chunk_ids`` that appear among the top-5 retrieved
  ``external_id``s — ``|gold ∩ top5| / |gold|`` in ``[0, 1]``. So a row
  with one of two gold ids retrieved scores 0.5 (not 0.0); only a row
  whose gold ids are *all* missing scores 0.0, and a row with no gold
  ids at all is 0.0 by convention. (Partial credit is locked by
  ``tests/test_eval_run.py::test_score_recall_at_5_partial_credit``.)
- ``correctness``:   per-row fraction of expected-output content tokens
  that appear in the generated answer (a deterministic string-overlap
  proxy for the LLM-as-judge correctness rubric; no real-judge path
  exists yet).

Run shape matches ``eval_harness.runner.RunResult`` so ``eval-harness
diff-json`` can compare current vs baseline without modification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rag_kit import (
    CitationError,
    GeneratedAnswer,
    Refusal,
    TemplateGenerator,
    enforce_citations,
)
from rag_kit.generator import _CITE_PATTERN
from rag_kit.io_utils import atomic_write_text, check_writable, standing_in_for_a_missing_stderr
from rag_kit.retriever import RetrievalResult
from rag_kit.text import word_tokens

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "evals" / "dataset" / "rag_qa_v1.jsonl"
CORPUS_PATH = REPO_ROOT / "evals" / "dataset" / "corpus_v1.jsonl"
BASELINES_DIR = REPO_ROOT / "evals" / "baselines"
CURRENT_DIR = REPO_ROOT / "evals" / "current"

# `--post-comment` renders each suite delta by shelling out to `eval-harness
# diff-json`, which ships in the `[eval]` extra rather than the base install
# (see pyproject). Both the pre-check in `main` and the guard in
# `_diff_markdown` name the extra so the operator gets a fix, not a stack.
_EVAL_HARNESS_HINT = "eval-harness not found on PATH; install it with: pip install -e '.[eval]'"
_EVAL_HARNESS_MISSING = f"_({_EVAL_HARNESS_HINT})_"

SUITES = ("faithfulness", "recall_at_5", "correctness")


@dataclass(frozen=True)
class _Example:
    example_id: str
    input: str
    expected: str
    gold_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Chunk:
    external_id: str
    text: str


def _load_dataset(path: Path) -> list[_Example]:
    out: list[_Example] = []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        gold = tuple(row.get("provenance", {}).get("gold_chunk_ids", ()))
        expected = row["expected_outputs"][0]["value"]
        out.append(
            _Example(
                example_id=row["id"],
                input=row["input"],
                expected=expected,
                gold_chunk_ids=gold,
            )
        )
    if not out:
        raise ValueError(f"empty dataset at {path}")
    return out


def _load_corpus(path: Path) -> list[_Chunk]:
    out: list[_Chunk] = []
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        out.append(_Chunk(external_id=row["external_id"], text=row["text"]))
    return out


def _tokens(text: str) -> list[str]:
    # Unicode-aware since #285; the ASCII path is the old `[a-z0-9]+`.
    return word_tokens(text)


def _retrieve_in_memory(query: str, corpus: list[_Chunk], k: int) -> list[RetrievalResult]:
    """Token-overlap ranker that stands in for pgvector for hermetic CI.

    Scored by (count of query tokens present in chunk text) / (chunk
    token count + 1); ties broken by external_id for determinism.
    Returns ``RetrievalResult`` instances so downstream code (citations,
    generator) is identical to the production path.
    """
    q_tokens = set(_tokens(query))
    scored: list[tuple[float, _Chunk]] = []
    for chunk in corpus:
        c_tokens = _tokens(chunk.text)
        overlap = sum(1 for tok in c_tokens if tok in q_tokens)
        score = overlap / (len(c_tokens) + 1)
        scored.append((score, chunk))
    scored.sort(key=lambda pair: (-pair[0], pair[1].external_id))
    top = scored[:k]
    results: list[RetrievalResult] = []
    for rank_index, (score, chunk) in enumerate(top, start=1):
        results.append(
            RetrievalResult(
                external_id=chunk.external_id,
                text=chunk.text,
                metadata={},
                fused_score=score,
                ranks={"lex": rank_index, "dense": rank_index},
            )
        )
    return results


def _score_faithfulness(
    generated: GeneratedAnswer | Refusal, retrieved: list[RetrievalResult]
) -> tuple[float, str]:
    if isinstance(generated, Refusal):
        return 0.0, f"refused (reason={generated.reason})"
    try:
        enforce_citations(generated.text, retrieved)
    except CitationError as e:
        return 0.0, f"citation invalid: {e}"
    return 1.0, "all sentences cite a retrieved chunk"


def _score_recall_at_5(
    retrieved: list[RetrievalResult], gold_ids: tuple[str, ...]
) -> tuple[float, str]:
    if not gold_ids:
        return 0.0, "no gold_chunk_ids in dataset row"
    top_ids = {r.external_id for r in retrieved[:5]}
    hits = [g for g in gold_ids if g in top_ids]
    # Fractional recall@k (the standard metric), NOT a binary all-or-nothing
    # gate: a half-hit scores 0.5. Intentional and locked by
    # tests/test_eval_run.py::test_score_recall_at_5_partial_credit.
    score = len(hits) / len(gold_ids)
    return (
        score,
        f"hits {len(hits)}/{len(gold_ids)} (gold={list(gold_ids)}, top5={sorted(top_ids)})",
    )


def _answer_tokens(text: str) -> list[str]:
    """Content tokens of an answer with its ``[cite:<id>]`` markers removed.

    A marker names a chunk, it is not answer content, and a judge would not
    credit it (#404). Tokenized with the markers in, an id like
    ``doc-data-export`` supplied ``export`` to a row whose prose only said
    "exported", and that one token held the published correctness mean at
    0.90. Each marker becomes a space so the words either side stay apart.
    The same pattern the generator writes and ``enforce_citations`` reads.
    """
    return _tokens(_CITE_PATTERN.sub(" ", text))


def _score_correctness(generated: GeneratedAnswer | Refusal, expected: str) -> tuple[float, str]:
    if isinstance(generated, Refusal):
        return 0.0, f"refused (reason={generated.reason})"
    expected_tokens = set(_answer_tokens(expected)) - _STOP
    if not expected_tokens:
        return 0.0, "expected output had no content tokens"
    gen_tokens = set(_answer_tokens(generated.text)) - _STOP
    hits = expected_tokens & gen_tokens
    score = len(hits) / len(expected_tokens)
    return score, f"token overlap {len(hits)}/{len(expected_tokens)} ({sorted(hits)})"


_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "yes",
    }
)


@dataclass(frozen=True)
class _SuiteRow:
    example_id: str
    score: float
    reasoning: str


@dataclass(frozen=True)
class _SuiteRun:
    suite: str
    rows: list[_SuiteRow]
    git_sha: str | None

    def to_run_result(self, *, dataset_version: str, started_at: str | None = None) -> dict:
        """Render this run in ``eval_harness.runner.RunResult`` shape.

        ``started_at`` defaults to the real UTC time and is caller-overridable,
        which is :func:`eval_harness.runner.run_suite`'s own signature -- "the
        caller-overridable `started_at` and `run_id` so tests can pin them".
        The module docstring above claims this shape matches ``RunResult``, and
        until #221 this field was the one place that claim was false: it was the
        literal ``"2026-05-16T00:00:00Z"``, unconditionally, for every run ever
        written (D-020).

        It was not a determinism choice, because the record was never
        deterministic: ``git_sha`` comes from ``git rev-parse HEAD`` and
        ``run_id`` is ``sha256(suite|git_sha)``, so both move on every commit.
        Freezing only the timestamp produced a record that contradicts itself --
        a run asserted to have started 2026-05-16 against a commit created
        months later. Measured by re-running the documented command today: the
        sha moved from ``e40188cf`` to ``f4c6e8bd`` and the timestamp did not.

        The override is what makes the field testable rather than swapping one
        untestable value for another, and it is why ``write_runs`` resolves the
        stamp once for all three suites instead of letting each call
        :func:`_utc_now_iso` a few milliseconds apart.
        """
        mean = sum(r.score for r in self.rows) / len(self.rows) if self.rows else 0.0
        run_id = _new_run_id(self.suite, self.git_sha or "no-git")
        return {
            "run_id": run_id,
            "started_at": started_at or _utc_now_iso(),
            "suite": self.suite,
            "dataset_version": dataset_version,
            "judge_model": "deterministic-stub-v1",
            "judge_kappa": None,
            "mean_score": round(mean, 4),
            "n_rows": len(self.rows),
            "git_sha": self.git_sha,
            "rows": [
                {"example_id": r.example_id, "score": round(r.score, 4), "reasoning": r.reasoning}
                for r in self.rows
            ],
        }


def _utc_now_iso() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``.

    Second resolution and a literal trailing ``Z``, matching
    ``eval_harness.runs.utc_now_iso`` rather than ``datetime.isoformat()``'s
    ``+00:00``: the run store sorts every listing with a *lexicographic* string
    compare on this column, so the two spellings would not sort against each
    other. Not imported from ``eval_harness`` because that package is the
    ``[eval]`` extra and this module is importable without it -- the same reason
    ``rag_kit/io_utils.py`` reimplements the harness's atomic write rather than
    depending on it.
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_run_id(suite: str, git_sha: str) -> str:
    h = hashlib.sha256(f"{suite}|{git_sha}".encode()).hexdigest()[:12]
    return f"{suite}_{h}"


def _git_sha() -> str | None:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return sha.decode().strip()
    except Exception:
        return None


def run_all_suites() -> list[_SuiteRun]:
    examples = _load_dataset(DATASET_PATH)
    corpus = _load_corpus(CORPUS_PATH)
    generator = TemplateGenerator()
    sha = _git_sha()

    faith: list[_SuiteRow] = []
    recall: list[_SuiteRow] = []
    correctness: list[_SuiteRow] = []

    for ex in examples:
        retrieved = _retrieve_in_memory(ex.input, corpus, k=5)
        gen_out = generator.generate(ex.input, retrieved, threshold=0.0)

        fs, fr = _score_faithfulness(gen_out, retrieved)
        rs, rr = _score_recall_at_5(retrieved, ex.gold_chunk_ids)
        cs, cr = _score_correctness(gen_out, ex.expected)

        faith.append(_SuiteRow(ex.example_id, fs, fr))
        recall.append(_SuiteRow(ex.example_id, rs, rr))
        correctness.append(_SuiteRow(ex.example_id, cs, cr))

    return [
        _SuiteRun("faithfulness", faith, sha),
        _SuiteRun("recall_at_5", recall, sha),
        _SuiteRun("correctness", correctness, sha),
    ]


def write_runs(
    runs: list[_SuiteRun],
    out_dir: Path,
    *,
    dataset_version: str,
    started_at: str | None = None,
) -> dict[str, Path]:
    """Write one ``RunResult`` JSON per suite.

    The ``started_at`` stamp is resolved **once** here and shared by all three
    suites (#221, D-020). One invocation of this script is one eval run; letting
    each suite call :func:`_utc_now_iso` separately would stamp three times a
    few milliseconds apart and, at this field's one-second resolution, usually
    produce the same value anyway -- the failure would surface as an occasional
    off-by-one-second split across a single run's three artifacts, which is
    exactly the kind of intermittent difference nobody diagnoses.
    """
    when = started_at or _utc_now_iso()
    # Every target before any write (#432): the writer refuses a read-only
    # suite file, and without this a read-only `correctness.json` was refused
    # only after `faithfulness.json` and `recall_at_5.json` had been replaced.
    for run in runs:
        check_writable(out_dir / f"{run.suite}.json")
    paths: dict[str, Path] = {}
    for run in runs:
        path = out_dir / f"{run.suite}.json"
        atomic_write_text(
            path,
            json.dumps(
                run.to_run_result(dataset_version=dataset_version, started_at=when), indent=2
            )
            + "\n",
        )
        paths[run.suite] = path
    return paths


# Both GitHub calls had no timeout, so a connection that was accepted and never
# answered blocked until the CI job's own cap (#276). Thirty seconds matches
# llm-eval-harness's poster (`comment._do_request`).
_GITHUB_TIMEOUT_S = 30


def _post_composite_comment(repo: str, pr: int, deltas: dict[str, str], token: str | None) -> bool:
    """Composite sticky comment with all three suite deltas.

    Avoids ``eval-harness comment`` (it uses a single hardcoded marker)
    so the three suites share one comment instead of overwriting each
    other. Marker below is repo-private to keep this comment from
    colliding with the harness's own demo marker.

    Returns True when the comment was posted (or when there is no token and
    the body was printed as a dry run), False when the API call failed. The
    caller turns a False into a non-zero exit so a fork-PR 403 is visible to
    CI instead of being swallowed (#174).
    """
    marker = "<!-- rag-production-kit:eval-sticky -->"
    body_parts = [marker, "", "# Eval delta — rag-production-kit"]
    body_parts.append("")
    body_parts.append(
        "Three suites against the synthetic `rag-qa-v0.1` golden set; current vs committed baseline."
    )
    body_parts.append("")
    for suite in SUITES:
        body_parts.append(f"## `{suite}`")
        body_parts.append("")
        body_parts.append(deltas.get(suite, "_(no delta produced)_"))
        body_parts.append("")

    body = "\n".join(body_parts)

    if token is None:
        print("(dry-run: no GITHUB_TOKEN; comment body printed below)\n")
        print(body)
        return True

    # Find an existing sticky comment by marker.
    list_url = f"https://api.github.com/repos/{repo}/issues/{pr}/comments?per_page=100"
    req = urllib.request.Request(
        list_url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
    )
    existing_id: int | None = None
    try:
        with urllib.request.urlopen(req, timeout=_GITHUB_TIMEOUT_S) as resp:
            comments = json.loads(resp.read().decode())
            # A 200 can carry JSON that is not the comment list -- an error
            # object such as `{"message": ...}` -- and iterating that walked its
            # keys into `str.get`, an AttributeError past this guard (#276).
            if not isinstance(comments, list):
                raise ValueError(f"expected a list of comments, got {type(comments).__name__}")
            for c in comments:
                if isinstance(c, dict) and "id" in c and marker in (c.get("body") or ""):
                    existing_id = int(c["id"])
                    break
    # `URLError`, not `HTTPError`: the latter is a *subclass* of the former, so
    # the old guard covered "the API answered with an error status" but not "we
    # never reached the API" — a DNS failure or refused connection raised bare
    # `URLError` and escaped as a traceback from the one call site that had a
    # guard (#174). A network outage is precisely the condition this warning
    # exists for, and it was the one condition it did not cover. Failing to
    # *list* is still non-fatal: the worst case is posting a second sticky
    # comment instead of editing the first.
    #
    # `OSError` rather than `URLError` (its parent), and `ValueError` too
    # (#276): a timeout raised while reading the body is a `TimeoutError`, not
    # a `URLError`, and a 200 whose body is a proxy's HTML page is a
    # `JSONDecodeError`. Both escaped this "non-fatal" guard as tracebacks.
    except (OSError, ValueError) as e:
        print(f"warning: failed to list PR comments: {e}", file=sys.stderr)

    payload = json.dumps({"body": body}).encode()
    if existing_id is not None:
        edit_url = f"https://api.github.com/repos/{repo}/issues/comments/{existing_id}"
        req = urllib.request.Request(
            edit_url,
            data=payload,
            method="PATCH",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
        )
    else:
        create_url = f"https://api.github.com/repos/{repo}/issues/{pr}/comments"
        req = urllib.request.Request(
            create_url,
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
            },
        )
    # The write call needs its own guard, and a different one from the read
    # above. Pre-#174 this `urlopen` was bare while the list call was wrapped,
    # so the identical exception class was a warning when *reading* comments
    # and an unhandled crash when *writing* one. The canonical trigger is a
    # fork PR: on `pull_request` from a fork `GITHUB_TOKEN` is read-only, so
    # listing succeeds and creating returns 403 — the CI step died with a
    # `urllib.error.HTTPError: HTTP Error 403: Forbidden` stack instead of a
    # legible message. 401 (bad token) and 404 (wrong repo/PR) took the same
    # path.
    #
    # `HTTPError` is caught before `URLError` because it is a subclass and
    # carries the response body, which is where GitHub explains *why*
    # ("Resource not accessible by integration" for the fork case). The old
    # `resp.status >= 300` check below this call was dead code: `urlopen`
    # raises `HTTPError` for every status >= 400 and transparently follows
    # 3xx, so control never reached it with a >= 300 status — a dead guard
    # sitting next to the live gap. Reading `resp.status` on the success path
    # instead keeps a real assertion that the API accepted the write.
    try:
        with urllib.request.urlopen(req, timeout=_GITHUB_TIMEOUT_S) as resp:
            if resp.status not in (200, 201):
                print(
                    f"::error::comment post returned unexpected status {resp.status}",
                    file=sys.stderr,
                )
                return False
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace").strip()
        print(
            f"::error::failed to post PR comment: HTTP {e.code} {e.reason}"
            + (f" — {detail}" if detail else ""),
            file=sys.stderr,
        )
        return False
    except OSError as e:
        # `URLError` and everything else the socket can raise: a `TimeoutError`
        # from reading the response is not a `URLError` (#276).
        reason = e.reason if isinstance(e, urllib.error.URLError) else e
        print(f"::error::failed to post PR comment: {reason}", file=sys.stderr)
        return False
    return True


class DiffFailedError(RuntimeError):
    """`eval-harness diff-json` ran but produced no delta (#299)."""


def _diff_markdown(current: Path, baseline: Path) -> str:
    """Shell out to `eval-harness diff-json --format markdown`.

    Keeps the diff rendering identical to llm-eval-harness's own output.

    Raises `DiffFailedError` when the subcommand runs but yields no delta
    (#299); `main` turns that into exit 2 without posting.

    `check=False` covers "the subcommand exited non-zero"; it does not cover
    "there is no such executable". `eval-harness` ships in the ``[eval]``
    extra, not the base install, so on a plain `pip install -e .` this raised a
    raw `FileNotFoundError` traceback mid-way through `--post-comment` (#174) —
    after the results were already written, which reads as a partial success.
    `main` pre-checks the binary so the operator gets an actionable exit 2
    before any work happens; this guard covers the direct-call path.
    """
    try:
        out = subprocess.run(
            [
                "eval-harness",
                "diff-json",
                "--current",
                str(current),
                "--baseline",
                str(baseline),
                "--format",
                "markdown",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return _EVAL_HARNESS_MISSING
    # A delta is a 0 (clean) or 1 (flagged) exit WITH markdown on stdout.
    # Anything else is a failed diff, and it used to be posted as the delta:
    # `out.stdout or out.stderr` fell through to stderr, so a corrupt suite
    # JSON's traceback became the PR's eval comment at exit 0 (#299). The
    # check is on the SHAPE, not on the exit code alone, because the
    # eval-harness this repo pins exits 1 for both a flagged row and an
    # uncaught exception on bad input -- the exit-2 path #289's preview loop
    # stops on does not exist in that version. A crash prints nothing to stdout.
    if out.returncode not in (0, 1) or not out.stdout.strip():
        stderr_lines = out.stderr.strip().splitlines()
        raise DiffFailedError(
            f"eval-harness diff-json --current {current} --baseline {baseline} "
            f"exited {out.returncode} with no delta"
            + (f": {stderr_lines[-1]}" if stderr_lines else "")
        )
    return out.stdout


@standing_in_for_a_missing_stderr()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-baselines",
        action="store_true",
        help="Overwrite committed baselines with this run.",
    )
    parser.add_argument(
        "--post-comment",
        action="store_true",
        help="Render diffs against baselines and post a composite PR sticky comment.",
    )
    parser.add_argument("--repo", default=None, help="`owner/name` for the sticky comment.")
    parser.add_argument("--pr", type=int, default=None, help="PR number for the sticky comment.")
    parser.add_argument(
        "--token-env", default="GITHUB_TOKEN", help="Env var to read the API token from."
    )
    parser.add_argument(
        "--suite",
        default=None,
        help=(
            "Write / diff only one suite of "
            f"{{{', '.join(SUITES)}}}. Default: all three. "
            "Useful for iterative scorer dev (e.g. updating one baseline without clobbering others)."
        ),
    )
    args = parser.parse_args(argv)

    if args.suite is not None and args.suite not in SUITES:
        print(
            f"--suite {args.suite!r}: unknown suite. Known: {', '.join(SUITES)}",
            file=sys.stderr,
        )
        return 2

    # The two outputs cannot share a run (#231, D-024). `--write-baselines`
    # sends this run to `evals/baselines/`, and `--post-comment` diffs
    # `evals/current/` against `evals/baselines/` -- so together they posted
    # the *last committed* current run against the baseline this invocation
    # had just overwritten: regressions this run never produced, as the PR's
    # eval gate, at exit 0. Once the baseline is the run itself there is no
    # delta to post. Refused here, with the other operator-input checks, so
    # nothing is written first.
    if args.write_baselines and args.post_comment:
        print(
            "--write-baselines and --post-comment cannot be combined: the comment "
            "diffs evals/current/ against evals/baselines/, and this run would be "
            "the baseline. Refresh baselines in one invocation and post from another.",
            file=sys.stderr,
        )
        return 2

    # `--post-comment`'s own operator-input checks, here with the others and
    # before `run_all_suites()` (#249). They sat after `write_runs`, so a
    # refused invocation still rewrote the tracked `evals/current/*.json` --
    # the "partially-succeeded run" #174's comment below set out to prevent,
    # which moved the binary check but not past the write.
    if args.post_comment:
        if not args.repo or args.pr is None:
            print("--post-comment requires --repo and --pr", file=sys.stderr)
            return 2
        # `_diff_markdown` shells out to `eval-harness`, which lives in the
        # `[eval]` extra — on a base install that used to surface as a raw
        # FileNotFoundError *after* the results were written (#174). A missing
        # required tool is operator-environment input, the same class as
        # `--post-comment` without `--repo`, hence 2.
        if shutil.which("eval-harness") is None:
            print(f"--post-comment requires {_EVAL_HARNESS_HINT}", file=sys.stderr)
            return 2

    runs = run_all_suites()
    if args.suite is not None:
        # Compute is one pass over the dataset (scoring is cheap); the
        # filter applies to disk writes + comment rendering only.
        runs = [r for r in runs if r.suite == args.suite]

    target_dir = BASELINES_DIR if args.write_baselines else CURRENT_DIR
    # `write_runs` delegates to `atomic_write_text`, which raises OSError on an
    # unwritable target — a read-only mount, a `PermissionError` on the parent,
    # or a path component that is a file (`NotADirectoryError`). Bare, each
    # escaped as a raw traceback at exit 1 from a script that already speaks the
    # 0/2 contract two checks above (#174). `scripts/bench_streaming.py`'s #172
    # comment asserted this translation already lived here; it did not, which is
    # how the sweep that fixed that file missed its own stated sibling.
    try:
        written = write_runs(runs, target_dir, dataset_version="rag-qa-v0.1")
    except OSError as e:
        print(f"::error::failed to write eval results under {target_dir}: {e}", file=sys.stderr)
        return 2
    for _, path in written.items():
        try:
            rel = path.relative_to(REPO_ROOT)
            print(f"wrote {rel}")
        except ValueError:
            # Tests may redirect CURRENT_DIR to a tmp_path outside REPO_ROOT.
            print(f"wrote {path}")

    if args.post_comment:
        import os

        # Blank counts as absent (#316). `.env.example` ships `GITHUB_TOKEN=`
        # empty and the documented loader exports it as "", which is not None:
        # the dry run was skipped and the post went out as `Bearer ` -> 401.
        token = (os.environ.get(args.token_env) or "").strip() or None
        deltas: dict[str, str] = {}
        for suite in SUITES:
            if args.suite is not None and suite != args.suite:
                # Keep the composite-comment shape stable for CI consumers;
                # the unselected rows render as a clear skip note rather
                # than dropping out of the table entirely.
                deltas[suite] = "_(skipped via --suite filter)_"
                continue
            cur = CURRENT_DIR / f"{suite}.json"
            base = BASELINES_DIR / f"{suite}.json"
            if not base.exists():
                deltas[suite] = f"_(no baseline at {base.relative_to(REPO_ROOT)})_"
                continue
            try:
                deltas[suite] = _diff_markdown(cur, base)
            except DiffFailedError as e:
                # Nothing is posted (or dry-run printed): a comment missing one
                # suite's delta would read as a clean run. 2, the code #289's
                # preview loop uses for a diff that fails on its input.
                print(f"::error::{suite}: {e}", file=sys.stderr)
                return 2
        # A failed post is a real failure, not a warning: the whole point of
        # `--post-comment` is that the delta reaches the PR. Returning 0 here
        # let a fork-PR 403 pass as a green CI step with the eval delta silently
        # missing (#174). 1, not 2 — 2 is this script's operator-input code
        # (unknown `--suite`, `--post-comment` without `--repo`/`--pr`), and a
        # rejected API call is neither operator input nor success.
        if not _post_composite_comment(args.repo, args.pr, deltas, token):
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
