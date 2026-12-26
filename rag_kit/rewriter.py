"""Pre-retrieval query rewriting / decomposition.

A `Rewriter` takes the raw user query and returns 1..K sub-queries plus a
short reasoning string explaining the decomposition. Multi-hop questions
benefit from being split into independently retrievable parts: "Who is
the CEO of X and where did they work before?" retrieves better when
issued as the two sub-queries "Who is the CEO of X" and "Where did <CEO>
work before" — at minimum, two retrieval passes each see a query whose
embedding is concentrated on one entity instead of being split between
two.

The protocol is intentionally narrow — one method, structured input,
structured output — so backends can be swapped without changing call
sites. Same single-method-protocol seam as `Reranker` (D-005) and
`Generator` (D-008).

Two rewriters ship in this module:

- `TemplateRewriter` — local default, dep-free, deterministic.
  Rule-based decomposition over a handful of common multi-hop patterns
  ("X and Y", "A. Then B.", "Compare X with Y"). The hermetic-CI
  rationale of D-006 / D-013 applies here too: the full rewrite-and-
  retrieve flow is exercised in CI without an API key, and the rewrite
  output is reproducible across runs.
- `AnthropicRewriter` — production binding, lazy-imports the
  `anthropic` SDK so the module loads without it. Gated by the existing
  `rag-anthropic` extra (same extra as `AnthropicGenerator`).

Wire into `Retriever.search(query, k, *, rewriter=...)`. The rewriter is
always opt-in (mirrors D-007) so existing callers keep their behavior.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from .text import FORMAT_CHARACTERS as _FORMAT_CHARACTERS
from .text import SENTENCE_CLOSERS as _SENTENCE_CLOSERS
from .text import SENTENCE_TERMINATORS as _SENTENCE_TERMINATORS
from .text import is_blank, word_tokens


@dataclass(frozen=True)
class RewriteResult:
    """Output of a rewriter: 1..K sub-queries plus a reasoning string.

    A single-element `sub_queries` means the rewriter chose not to
    decompose (the query already retrieves well as-is). Callers that
    treat the rewriter as opt-in pre-retrieval can use that length to
    decide whether the retrieval path branches into per-sub-query
    hybrid search + fusion, or stays single-shot.
    """

    sub_queries: tuple[str, ...]
    reasoning: str

    def __post_init__(self) -> None:
        # The one value every rewriter returns, so the one place to refuse a
        # bare string (#260). `Retriever.search` iterates `sub_queries`, and a
        # custom rewriter returning `sub_queries="who wrote Macbeth"` ran one
        # hybrid search per character and fused the results.
        if isinstance(self.sub_queries, (str, bytes, bytearray)):
            fix = (
                f"pass ({self.sub_queries!r},)"
                if isinstance(self.sub_queries, str)
                else "decode it first"
            )
            raise ValueError(
                f"sub_queries must be a sequence of query strings, not a bare "
                f"{type(self.sub_queries).__name__}: {self.sub_queries!r} would be searched "
                f"one character at a time -- {fix}"
            )
        # A blank sub-query (#424): `Retriever.search` would embed and search it
        # for a guaranteed `[]`. A non-str element is left to the retriever's
        # type check (#422), and a non-sequence to its own error.
        if isinstance(self.sub_queries, (tuple, list)):
            for idx, sq in enumerate(self.sub_queries):
                if isinstance(sq, str) and is_blank(sq):
                    raise ValueError(f"sub_queries[{idx}] must be non-empty; got {sq!r}")


class Rewriter(Protocol):
    """Single-method seam for swapping rewriter backends."""

    def rewrite(self, query: str) -> RewriteResult:
        """Return 1..K sub-queries for `query`, with a short reasoning string."""


# ----------------------------------------------------------------------
# Local default: rule-based decomposition (dep-free, deterministic)
# ----------------------------------------------------------------------


# "compare X with Y", "compare X and Y", "compare X to Y"
#
# "Compare and contrast X and Y" is the same request with a two-word verb. The
# pattern used to read only `compare` as the verb, so the lazy first operand
# began at "and contrast" and the first sub-query was "What is and contrast X?"
# (#465). `and contrast` / `& contrast` now belong to the verb. The lookahead in
# front of `a` keeps the engine from backing off to the one-word verb when the
# two-word form finds no operands ("Compare and contrast and Y" would otherwise
# still yield "What is and contrast?"); such a query is left undecomposed.
_COMPARE_RE = re.compile(
    r"^\s*compare(?:\s+(?:and|&)\s+contrast)?\s+"
    r"(?!(?:and|&)\s+contrast\b)"
    r"(?P<a>.+?)\s+(?:with|to|and|vs\.?|versus)\s+(?P<b>.+?)\s*\??\s*$",
    re.IGNORECASE,
)

# "X. Then Y." — sequential-step decomposition. Matches a sentence-ending
# punctuation followed by "Then " (case-insensitive). The literal `Then|then`
# alternation only covered those two casings, so an emphatic all-caps/mixed-case
# connective ("X. THEN Y.", "X. ThEn Y.") silently failed to decompose despite
# the "case-insensitive" claim above. Use re.IGNORECASE like the sibling
# patterns (_THEN_PREFIX, _COMPARE_RE, _AND_SPLIT_RE); the downstream strip is
# already case-insensitive so any casing is cleaned. `then\b` still requires a
# word boundary, so a content word like "thence" does not false-split.
#
# The terminator class is NOT ASCII-only. Besides ASCII `.!?` it includes `…`
# (U+2026 ellipsis), `。` (ideographic full stop), `！`/`？` (fullwidth), and `؟`
# (Arabic question mark) — the same enders `generator._SENTENCE_SPLIT` (#144) and
# `_TERMINATORS` (#94/#111) already recognize. A first step ending in one of
# these (common from a CJK/Arabic IME) previously failed the `[.!?]` lookbehind,
# so the multi-step query never decomposed and retrieval degraded for non-ASCII
# locales (#146, sibling of #144).
# A closing quote/bracket may sit between the terminator and the whitespace
# ("...revenue rose." Then ...", "(...compute it.) Then ..."). With only the bare
# terminator lookbehind, that intervening punctuation hid the boundary and the
# multi-step query silently failed to decompose — the exact adjacency assumption
# `generator._SENTENCE_SPLIT` carried until #161 added an optional-closing-punct
# second lookbehind. Mirror that fix here with the identical closing-punct class
# (`[\"”’')\]]`) so the two split sites stay in parity (#161 sibling). Python's
# `re` forbids a variable-width lookbehind, so the two fixed-width alternatives
# are alternated; the closing punct stays attached to the preceding step.
# The terminator set is `text.SENTENCE_TERMINATORS`, the one the generator's
# splitter uses (#301), and the closers are `text.SENTENCE_CLOSERS`, its closer
# set (#320). Python's `re` forbids a variable-width lookbehind, so this used two
# fixed-width alternatives -- a terminator, or a terminator and ONE closer from a
# six-character class. After #262 widened the generator to 26 closers in runs,
# `.»`, `.」`, `.）`, `.**` and `.")` before "Then" no longer decomposed. So the
# candidate gaps are found here and the text before each is checked instead.
#
# A format character (category Cf) may sit in the closer run, as in the
# generator's splitter (#431): `What is RAG.\u200b" Then ...` did not decompose
# while `What is RAG." Then ...` did. `_norm` keeps a format-only run between two
# characters (#430), so it reaches here; a blank run holding whitespace is
# already one space by then, which is why `_THEN_GAP` and the gaps below stay
# `\s+`. The same holds for the compare and "and" sentence gaps below.
_FORMAT = re.escape(_FORMAT_CHARACTERS)
_THEN_GAP = re.compile(r"\s+(?=then\b)", re.IGNORECASE)
_ENDS_A_SENTENCE = re.compile(
    rf"[{re.escape(_SENTENCE_TERMINATORS)}][{re.escape(_SENTENCE_CLOSERS)}{_FORMAT}]*$"
)


# A sentence end followed by more text, for the compare entities and the "and"
# conjuncts (#364, #373). Every terminator except the ASCII `.`, which is
# ambiguous with an abbreviation. Chinese and Japanese put no space after
# `。！？`, so the first form missed `MySQL？Which one ...` (#373). The second
# form is the generator's unspaced CJK boundary (#262): a CJK stop and then a
# character that is not whitespace, a closer or another terminator, so a
# trailing `？！` or `。」` is not a gap.
_CJK_TERMINATORS = "。！？｡"
_HARD_SENTENCE_GAP = re.compile(
    rf"[{re.escape(_SENTENCE_TERMINATORS.replace('.', ''))}][{re.escape(_SENTENCE_CLOSERS)}{_FORMAT}]*\s+\S"
    rf"|[{_CJK_TERMINATORS}][{_FORMAT}]*(?=[^\s{re.escape(_SENTENCE_CLOSERS + _SENTENCE_TERMINATORS)}{_FORMAT}])"
)

# The "and" conjuncts use a narrower rule (#376). An ASCII `!` and `…` also
# sit inside one sentence: "Yahoo! Japan", "Jeopardy! today", a quoted
# "Help!" or 'Wait… What'. `_HARD_SENTENCE_GAP` counted them, so those
# questions stopped splitting after #373. Here `!` and `…` (and any closers)
# are a gap only when whitespace and then a capitalised word that begins a
# question follow them ("What is RAG! What is BM25 ..."). Every other
# terminator is a gap as it is above. The compare entities (#364) still use
# `_HARD_SENTENCE_GAP`.
#
# An ASCII `?` sits inside one sentence too, at the end of a quoted title:
# 'When was "Who Framed Roger Rabbit?" released and ...' (#378). #376 kept `?`
# hard, so those stopped splitting. A `?` is not a gap when one or more
# closers, whitespace and a lowercase letter follow it. Any other `?` still
# is: before a capitalised word of any kind ('What is RAG? Tell me ...'), and
# a bare `?` before a lowercase word ('What is RAG? what is BM25 ...'), where
# no closer says the `?` belongs to a quotation.
_SOFT_TERMINATORS = "!…"
_AND_HARD_GAP = re.compile(
    rf"[{re.escape(_SENTENCE_TERMINATORS.replace('.', '').replace('!', '').replace('…', '').replace('?', ''))}]"
    rf"[{re.escape(_SENTENCE_CLOSERS)}{_FORMAT}]*\s+\S"
    rf"|[{_CJK_TERMINATORS}][{_FORMAT}]*(?=[^\s{re.escape(_SENTENCE_CLOSERS + _SENTENCE_TERMINATORS)}{_FORMAT}])"
)
_AND_SOFT_GAP = re.compile(
    rf"[{re.escape(_SOFT_TERMINATORS)}][{re.escape(_SENTENCE_CLOSERS)}{_FORMAT}]*\s+(?=\S)"
)
_AND_QUESTION_GAP = re.compile(rf"\?([{re.escape(_SENTENCE_CLOSERS)}{_FORMAT}]*)\s+(?=\S)")


def _spans_a_sentence(conjunct: str) -> bool:
    """Whether an "and" conjunct holds a sentence end with more text after it (#373, #376, #378)."""
    if _AND_HARD_GAP.search(conjunct):
        return True
    for gap in _AND_QUESTION_GAP.finditer(conjunct):
        # A quoted title's `?`: a closer, then the sentence goes on in lowercase.
        # A format character alone is no closer (#431).
        has_closer = gap.group(1).strip(_FORMAT_CHARACTERS)
        if not (has_closer and conjunct[gap.end()].islower()):
            return True
    for gap in _AND_SOFT_GAP.finditer(conjunct):
        rest = conjunct[gap.end() :]
        if rest[0].isupper() and _looks_like_question(rest):
            return True
    return False


def _then_parts(query: str) -> list[str]:
    """`query` split at every `then` that follows a sentence end (and its closers)."""
    parts: list[str] = []
    start = 0
    for gap in _THEN_GAP.finditer(query):
        if _ENDS_A_SENTENCE.search(query, start, gap.start()):
            parts.append(query[start : gap.start()])
            start = gap.end()
    parts.append(query[start:])
    return parts


# Strip the leading "Then" connective from each split part. The split above
# fires on `then\b` (a word boundary), so the connective can be followed by
# punctuation — "Then, ...", "Then; ...", "Then- ..." — not just a space.
# Mirror that here: consume `then` + word boundary + any following non-word
# characters. (A bare `startswith("then ")` only handled the space case, so a
# punctuated connective leaked into the sub-query.) `then\b` won't touch a
# content word like "thence" (no boundary), consistent with the split. See #92.
#
# Only SEPARATOR punctuation goes with the connective: `, ; :`, the dashes, and
# an ellipsis (`…` or a run of dots). The first pattern was `then\b\W*`, and
# `\W` also matched the opening punctuation of the step's own content, so
# `Then "Dune" ...` became `Dune" ...` and `Then (optionally) ...` became
# `optionally) ...`, leaving the closer unbalanced (#332). The same happened to
# `**`, a backtick, `¿`, `「` and the `.` of `.NET`. #320/#322 keep closers;
# this keeps their openers. A single `.` is not a separator for that reason.
_THEN_PREFIX = re.compile(r"^then\b\s*(?:(?:[,;:…‐-―-]|\.{2,})+\s*)?", re.IGNORECASE)

# Conjunction split for "X and Y" / "X, and Y" — bounded so we don't
# over-fragment a query like "wine and cheese pairings". Only fire when
# at least one side parses to a question shape ("who/what/where/when/
# why/how/which/is/are/does/did/can/will/should").
_AND_SPLIT_RE = re.compile(r"\s*,?\s+and\s+", re.IGNORECASE)

# Sentence terminators stripped before a canonical "?" is re-appended to each
# conjunct (#94, #111). The set is deliberately NOT ASCII-only: CJK/Arabic IME
# input commonly ends a question with a full-width `？` (U+FF1F), full-width
# `！` (U+FF01), ideographic `。` (U+3002), Arabic `؟` (U+061F), or an ellipsis
# `…` (U+2026, common LLM/IME autocorrect of "..."). Stripping only ASCII `?.!`
# left those non-ASCII enders in place, so `+ "?"` stacked a doubled terminator
# ("... work？?", "... Java…?"). Used as an `str.rstrip` argument at both strip
# sites so the well-formed-question contract holds for non-ASCII locales, and
# kept in parity with the `…`-aware `_then_parts` and `generator._SENTENCE_SPLIT`
# (#150, sibling of #144/#146).
# (#301) Now `text.SENTENCE_TERMINATORS`, the splitter's own set: a question ending in `।` or `۔`
# kept it, and got a `?` stacked on top.
_TERMINATORS = _SENTENCE_TERMINATORS

_QUESTION_PREFIXES = (
    "who",
    "what",
    "where",
    "when",
    "why",
    "how",
    "which",
    "whose",
    "whom",
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "does",
    "did",
    "do",
    "can",
    "could",
    "will",
    "would",
    "should",
)


def _norm(text: str) -> str:
    """`text` with each separating run of blank characters made one space, and the ends stripped.

    Blank is `is_blank`'s rule, whitespace or a format character (#427). The
    whitespace-only version kept a `"\u200b"` or `"\ufeff"` beside a space or at
    an end, so `"What is RAG. Then \u200b"` kept a zero-width step that
    `RewriteResult` refuses (#424). The same leftovers gave `"What is \u200b?"`,
    a doubled `"RAG?\u200b?"`, and a `"\u200bCompare ..."` or `"RAG.\u200b Then"`
    that no longer split as its whitespace twin does. A run is a separator when
    it holds whitespace or touches an end. A format-only run between two other
    characters is part of the word (a ZWNJ in Persian, a soft hyphen, a ZWJ) and
    is kept.
    """
    out: list[str] = []
    run: list[str] = []
    for ch in text:
        if is_blank(ch):
            run.append(ch)
            continue
        if run and out:
            if any(c.isspace() for c in run):
                out.append(" ")
            else:
                out.extend(run)
        run = []
        out.append(ch)
    return "".join(out)


def _looks_like_question(s: str) -> bool:
    head = _norm(s).lower()
    if not head:
        return False
    first_word = head.split(" ", 1)[0].rstrip(",?:")
    # Classify the head only; the sub-query must retain its original wording.
    first_word = first_word.replace("’", "'")
    if first_word.endswith("n't"):
        first_word = first_word[:-3]
        first_word = {"ca": "can", "wo": "will"}.get(first_word, first_word)
    else:
        for suffix in ("'s", "'re"):
            if first_word.endswith(suffix):
                root = first_word[: -len(suffix)]
                # Auxiliary names can be possessives ("Will's biography").
                if root in ("who", "what", "where", "when", "why", "how", "which"):
                    first_word = root
                break
    return first_word in _QUESTION_PREFIXES


def _split_then(query: str) -> list[str] | None:
    parts = _then_parts(query)
    if len(parts) < 2:
        return None
    cleaned = []
    for raw in parts:
        s = _norm(raw)
        # Strip the leading "Then" connective so the sub-query reads as an
        # independent question — including when it's followed by punctuation
        # rather than a space (see _THEN_PREFIX / #92).
        s = _THEN_PREFIX.sub("", s)
        # A step is kept when it has something to search for: a `word_tokens`
        # token, the property `is_blank` stands for (#424, #427). The character
        # test alone kept a punctuation-only step, so "Install the CLI. Then?"
        # became ('Install the CLI.', '?') and the `?` was searched (#447).
        if word_tokens(s):
            cleaned.append(s)
    if len(cleaned) >= 2:
        return cleaned
    return None


# The trailing run of terminators and closers that `_as_question` rewrites
# (#322). The two strip sites used `rstrip(_TERMINATORS)`, which stops at the
# last character. A closing quote, bracket or markdown emphasis after the
# terminator (`"Dune?"`, `fusion?)`, `**RAG?**`) hid the terminator, and the
# appended `?` stacked a second one after the closer. That is the same doubled
# terminator #94/#111/#132/#150 removed for the bare case. The closers are
# the generator's set (`text.SENTENCE_CLOSERS`), the one #320 gave the
# Then-split. A format character in the run is dropped with the terminators
# (#431), so `"Dune?\u200b"` reads as `"Dune?"` does.
_TRAILING_PUNCT = re.compile(rf"[{re.escape(_TERMINATORS + _SENTENCE_CLOSERS)}{_FORMAT}]+$")


def _as_question(s: str) -> str:
    """`s` ending in exactly one `?`, after any closers that end it (#322).

    The terminators in the trailing punctuation run are dropped and the
    closers are kept in order, so `What is "Dune?"` becomes `What is "Dune"?`
    and `What is **RAG?**` becomes `What is **RAG**?`. A run with no closer
    behaves as the old `rstrip(_TERMINATORS) + "?"`. Internal punctuation, such
    as a decimal like 3.5, is not part of the run and is left alone.
    """
    tail = _TRAILING_PUNCT.search(s)
    if tail is None:
        return s + "?"
    closers = "".join(
        ch for ch in tail.group() if ch not in _TERMINATORS and ch not in _FORMAT_CHARACTERS
    )
    return s[: tail.start()] + closers + "?"


def _split_compare(query: str) -> list[str] | None:
    match = _COMPARE_RE.match(query)
    if not match:
        return None
    # An entity never spans a sentence boundary (#364). `_COMPARE_RE` is
    # anchored `^...$` with a lazy `b`, and compare runs before the Then-split,
    # so "Compare BM25 with dense retrieval. Then explain which is faster."
    # became ('What is BM25?', 'What is dense retrieval. Then explain which is
    # faster?') and the `Then` step was lost. Compare stays first for a single
    # sentence; a query the Then-split decomposes goes to the Then-split.
    if len(_then_parts(query)) > 1:
        return None
    a = _norm(match.group("a"))
    b = _norm(match.group("b"))
    if is_blank(a) or is_blank(b):
        return None
    # And an unambiguous sentence end inside an entity ("MySQL? Which one is
    # cheaper to host") refuses the match too. A bare ASCII `.` is left out:
    # it also ends abbreviations ("Compare St. Louis with Chicago"), and the
    # `.`-then-`Then` case is the one the check above already handles.
    if _HARD_SENTENCE_GAP.search(a) or _HARD_SENTENCE_GAP.search(b):
        return None
    # Synthesize independent sub-queries about each entity. We don't try
    # to invent an attribute axis — that's the rewriter's caller's job.
    #
    # Strip a trailing sentence terminator from each entity before appending the
    # canonical "?", else "Compare X with Java." yields the malformed
    # doubled-terminator "What is Java.?" (and "…Java!" / "…Y。" likewise). The
    # `_COMPARE_RE` `b` group only strips a lone trailing "?", not "." / "!" /
    # the non-ASCII enders. This mirrors the `rstrip(_TERMINATORS)` the `and`-split
    # seam already applies (#94/#113); the compare seam predates that fix and was
    # never given the same treatment. Only a *trailing* terminator is stripped, so
    # internal punctuation (a decimal like "3.5") is preserved.
    # `_as_question` also strips a terminator that a closer follows (`"Java."`,
    # #322).
    return [_as_question(f"What is {a}"), _as_question(f"What is {b}")]


def _split_question_and(query: str) -> list[str] | None:
    """Split a multi-question conjunction like "Who is X and where did Y work?".

    Only fires when *both* halves of the split look like questions —
    otherwise "wine and cheese pairings" would split into two useless
    halves. Returns None if the heuristic doesn't apply.
    """
    stripped = query.strip().rstrip(_TERMINATORS).rstrip()
    parts = _AND_SPLIT_RE.split(stripped)
    if len(parts) < 2:
        return None
    out: list[str] = []
    for part in parts:
        s = _norm(part)
        if is_blank(s):
            return None
        if not _looks_like_question(s):
            return None
        # A conjunct never spans a sentence (#373, the rule #364 gave compare).
        # "What is RAG? What is BM25 and how does ..." split into 'What is RAG?
        # What is BM25?', two questions searched as one. Decline, as compare
        # does; a `?` right before the "and" ("Who is X? and where ...") ends
        # its own conjunct and still splits. A `!` or `…` counts only before a
        # new question, so "Yahoo! Japan" stays one sentence (#376), and a `?`
        # with a closer before a lowercase word is a quoted title's (#378).
        if _spans_a_sentence(s):
            return None
        # Re-append the question mark we stripped above so each sub-query
        # is a well-formed question. Strip any trailing sentence terminator
        # first: a conjunct that already ends in `.` or `!` (e.g. "What is the
        # price! and ...") would otherwise get a `?` stacked on top, yielding a
        # malformed "What is the price!?" and breaking the well-formed-question
        # contract. `rstrip(_TERMINATORS)` is idempotent on a lone trailing `?`,
        # covers non-ASCII enders (`？！。؟`, #111), and leaves internal
        # punctuation (a decimal like 3.5) untouched. `_as_question` also strips
        # a terminator that a closer follows (`"Dune?"`, #322).
        s = _as_question(s)
        out.append(s)
    return out if len(out) >= 2 else None


class TemplateRewriter:
    """Deterministic, dep-free decomposer for hermetic CI and offline tests.

    Tries a sequence of rule-based patterns and returns the first match's
    decomposition. If no pattern matches, returns the original query as a
    single-element `sub_queries` tuple — i.e., a no-op rewrite — with
    reasoning ``"no_decomposition"``.

    Patterns (in priority order):

    1. `compare X with Y` / `compare X and Y` → `[What is X?, What is Y?]`
       (`compare and contrast X and Y` reads the same way, #465),
       on a single sentence: a query the Then-split decomposes goes to it,
       and an entity never spans a `?`/`!`-style sentence end (#364).
    2. `A. Then B.` (sequential-step) → `[A, B]` with the leading "Then "
       stripped from B so each part is independently readable.
    3. `Who is X and where did Y work?` (multi-question conjunction) →
       split on `" and "` only if *both* halves look like questions
       (start with `who/what/where/...`) and neither spans a sentence (#373).
    4. Fallthrough: return `(query,)` with reasoning ``"no_decomposition"``.

    Not a substitute for an LLM-based rewriter. Use it for CI and offline
    benchmarks; use `AnthropicRewriter` (or your own implementation) in
    production. Same hermetic-CI rationale as `LexicalOverlapReranker`
    (D-006) and `TemplateGenerator` (D-008/D-013).
    """

    _MAX_SUB_QUERIES = 8

    def rewrite(self, query: str) -> RewriteResult:
        # `is_blank`, the retriever's rule (#424): `.strip()` let `"\u200b"` by.
        if not query or (isinstance(query, str) and is_blank(query)):
            raise ValueError("query must be non-empty")
        normalized = _norm(query)

        compare_split = _split_compare(normalized)
        if compare_split:
            return RewriteResult(
                sub_queries=tuple(compare_split[: self._MAX_SUB_QUERIES]),
                reasoning="compare_pattern",
            )

        then_split = _split_then(normalized)
        if then_split:
            return RewriteResult(
                sub_queries=tuple(then_split[: self._MAX_SUB_QUERIES]),
                reasoning="sequential_then_pattern",
            )

        and_split = _split_question_and(normalized)
        if and_split:
            return RewriteResult(
                sub_queries=tuple(and_split[: self._MAX_SUB_QUERIES]),
                reasoning="multi_question_and_pattern",
            )

        return RewriteResult(sub_queries=(normalized,), reasoning="no_decomposition")


# ----------------------------------------------------------------------
# Production: Anthropic-backed rewriter (lazy-imported via `rag-anthropic`)
# ----------------------------------------------------------------------


class AnthropicRewriter:
    """Production rewriter backed by the Anthropic API.

    Asks the model to decompose the user query into 1..K sub-queries and
    return strict JSON of the form
    ``{"sub_queries": [...], "reasoning": "..."}``. Output is parsed and
    validated; malformed responses raise ``ValueError`` rather than
    silently returning the original query so the caller can decide
    whether to fall back.

    The `anthropic` SDK is imported lazily so the module loads without
    the `rag-anthropic` extra installed. Real-API tests live in a
    separate workflow gated on `ANTHROPIC_API_KEY`; unit tests for this
    class use a fake client.
    """

    _SYSTEM_PROMPT = (
        "You decompose user questions into 1..K independently retrievable sub-queries. "
        "Rules:\n"
        "- If the question is simple (one entity, one attribute), return ONE sub-query "
        "  that equals the original question, with reasoning 'no_decomposition'.\n"
        "- If the question asks about multiple entities or multiple attributes that "
        "  benefit from separate retrieval, return 2..6 sub-queries, each a complete, "
        "  standalone question.\n"
        "- Never invent facts. Never resolve references across sub-queries (a pronoun "
        "  like 'they' should be left as a literal phrase to be resolved at the "
        "  next retrieval step, not replaced with a guessed entity).\n"
        "Respond with ONLY a JSON object of the form "
        '{"sub_queries": ["...", "..."], "reasoning": "..."}. '
        "Do not wrap the JSON in markdown or any prose."
    )

    _MAX_SUB_QUERIES = 6

    def __init__(
        self,
        *,
        model: str = "claude-opus-4-7",
        max_tokens: int = 400,
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._api_key = api_key
        self._client = client  # injectable for tests; otherwise built on first call

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import anthropic  # type: ignore
        except ImportError as e:  # pragma: no cover - exercised when extra not installed
            raise ImportError("install the `rag-anthropic` extra to use AnthropicRewriter") from e
        key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set and no api_key provided")
        self._client = anthropic.Anthropic(api_key=key)
        return self._client

    def rewrite(self, query: str) -> RewriteResult:
        # Before the paid call (#422): `bytes` has a `.strip()`, so `b"..."`
        # passed the emptiness check and was sent as the text `Query: b'...'`.
        if not isinstance(query, str):
            raise ValueError(f"query must be a string; got {type(query).__name__}")
        # Blank by the retriever's rule (#424), which counts `"\u200b"` too.
        if is_blank(query):
            raise ValueError("query must be non-empty")
        client = self._ensure_client()
        message = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self._SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Query: {query}"}],
        )
        raw_text = ""
        for block in getattr(message, "content", []) or []:
            chunk_text = getattr(block, "text", None)
            if chunk_text is None and isinstance(block, dict):
                chunk_text = block.get("text")
            if chunk_text:
                raw_text += chunk_text

        stripped = raw_text.strip()
        if not stripped:
            raise ValueError("AnthropicRewriter returned empty response")

        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise ValueError(f"AnthropicRewriter returned non-JSON output: {stripped!r}") from e
        if not isinstance(payload, dict):
            raise ValueError(f"AnthropicRewriter returned non-object JSON: {payload!r}")

        sub_queries_raw = payload.get("sub_queries")
        if not isinstance(sub_queries_raw, list) or not sub_queries_raw:
            raise ValueError(
                f"AnthropicRewriter response missing non-empty sub_queries: {payload!r}"
            )
        cleaned: list[str] = []
        for entry in sub_queries_raw:
            if not isinstance(entry, str):
                raise ValueError(f"sub_queries entry is not a string: {entry!r}")
            text = _norm(entry)
            # `is_blank`, not truthiness (#424): `_norm` strips whitespace but
            # keeps a `"\u200b"`, which `RewriteResult` now refuses.
            if not is_blank(text):
                cleaned.append(text)
        if not cleaned:
            raise ValueError("AnthropicRewriter sub_queries were all blank after normalization")
        # A punctuation-only entry beside a real one is dropped, as the
        # Then-split drops it (#447): `["Install the CLI", "?"]` searched the
        # `?` too. When no entry has a `word_tokens` token the list is kept as
        # it is, so a query that is itself only punctuation is not refused here.
        searchable = [text for text in cleaned if word_tokens(text)]
        if searchable:
            cleaned = searchable
        cleaned = cleaned[: self._MAX_SUB_QUERIES]
        reasoning = payload.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        return RewriteResult(sub_queries=tuple(cleaned), reasoning=reasoning)


__all__ = [
    "AnthropicRewriter",
    "RewriteResult",
    "Rewriter",
    "TemplateRewriter",
]
