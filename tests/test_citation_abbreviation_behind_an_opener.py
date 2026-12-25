"""An abbreviation with an opening bracket, quote or emphasis mark attached (#459).

`Use a cache (e.g. Redis) for hot keys [cite:doc-1].` was refused: the
abbreviation lookups read the whitespace token `(e.g.` with only its trailing
dots removed, `(e.g` is no abbreviation, and the period became a sentence end
with `Use a cache (e.g.` left uncited in front of it. The same happened for
`"Dr. Smith"`, `**Dr. Smith**`, `(U.S. Federal Reserve)` and `(Fig. 3)`.

The fix reads the token without its opening characters, in every place a token
is read. The risk of such a fix is the opposite error: a wrapped token reaching
a gate its bare form does not reach, and an uncited claim merging into the next
sentence and passing on that sentence's marker. So the main test here is a
differential. For every supported opener and every row of a table of claims
and continuations, the verdict of the sentence with the opener must equal the
verdict of the sentence without it. Nothing about the gates is restated; the
bare sentence is the oracle.
"""

from __future__ import annotations

import sys
import unicodedata

import pytest

from rag_kit import generator
from rag_kit.generator import (
    _ABBREVIATIONS,
    CitationError,
    _ends_in_abbreviation_token,
    _ends_with_abbreviation,
    enforce_citations,
    split_sentences,
)
from rag_kit.retriever import RetrievalResult

RETRIEVED = [
    RetrievalResult(external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1})
]

ZWSP = "\u200b"  # a format character (category Cf)


def _accepted(text: str) -> bool:
    try:
        enforce_citations(text, RETRIEVED)
    except CitationError:
        return False
    return True


# Supported: opening brackets (category Ps, which holds the low quote U+201E),
# opening quotes (Pi), the neutral quotes, markdown emphasis, runs of them, and
# a format character anywhere among them.
OPENERS = [
    "(",
    "[",
    "{",
    '"',
    "'",
    "“",  # left double quotation mark (Pi)
    "‘",  # left single quotation mark (Pi)
    "«",  # left guillemet (Pi)
    "„",  # low double quotation mark (Ps)
    "「",  # CJK left corner bracket (Ps)
    "（",  # fullwidth left parenthesis (Ps)
    "*",
    "**",
    "_",
    "__",
    '("',
    "(**",
    "(" + ZWSP,
    ZWSP + "(",
    ZWSP,
]

# Deliberately not supported, each read exactly as before the fix.
NOT_OPENERS = [
    "~~",  # strikethrough
    "`",  # code span
    "»",  # right guillemet (Pf), an opener in German and Danish typography
    "”",  # right double quotation mark (Pf), an opener in Swedish
    "—",  # em dash
    "/",
    "¿",  # inverted question mark
]

# `{o}` is where the opener goes: on the abbreviation, or (the last block) on
# the token in front of it, which two gates also read. Each row ends in the
# token under test.
CLAIMS = [
    # numeric reference: a non-boundary only before a digit
    "The answer is {o}no.",
    "The result is in {o}No.",
    "The latency curve in {o}Fig.",
    "It is in the second {o}vol.",
    "The derivation is {o}eq.",
    "The summary is on {o}pp.",
    # unit / title collision: the token's own case, and a number in front
    "The p50 was 5 {o}ms.",
    "The latency is reported in {o}ms.",
    "The form was signed by {o}Ms.",
    "The p50 was 5 {o}Ms.",
    # time, enumeration, attribution, company suffix: lowercase continuation
    "The outage started at 5 {o}p.m.",
    "The job runs at 9 {o}a.m.",
    "We support JSON, CSV, {o}etc.",
    "The method was introduced by Vaswani et {o}al.",
    "The vendor of record is Acme {o}Inc.",
    "The supplier is Beta {o}Co.",
    # name suffix, with the title sense of a capitalized `Sr.`
    "The company was founded by John Smith {o}Jr.",
    "The chairman is Henry Ford {o}Sr.",
    "The letter was signed by {o}Sr.",
    "The chairman is henry ford {o}sr.",
    # titles: capitalized is the title, lowercase is the word
    "The report by {o}Dr.",
    "The sermon by {o}Rev.",
    "This is the latest {o}rev.",
    "Ask your sales {o}rep.",
    # ungated entries
    "The office is in the {o}U.S.",
    "The store is on Main {o}St.",
    "Use a cache, {o}e.g.",
    "Use a cache, {o}i.e.",
    "Compare X {o}vs.",
    "For the proof, {o}cf.",
    # a lone capital: a non-boundary only in a name context
    "The supplement contains vitamin {o}C.",
    "The report by Dr. {o}J.",
    "The report by {o}J.",
    "The book by J. {o}K.",
    "Pick {o}A.",
    # not an abbreviation at all
    "The cache is {o}warm.",
    # the opener on the token in FRONT of the one whose period is in question
    "The report by {o}Dr. J.",
    "The book by {o}J. K.",
    "The chairman is {o}Ford Sr.",
    "The chairman is Henry {o}Ford Sr.",
    "The p50 was {o}5 ms.",
    "The form was signed by {o}5 Ms.",
]

# What follows the claim, after one space.
TAILS = [
    # no marker between: does the claim merge into the next sentence?
    "The next claim is cited [cite:doc-1].",
    "the next words continue it [cite:doc-1].",
    "3 replicas were lost [cite:doc-1].",
    "Smith) was filed [cite:doc-1].",
    'Redis" is used for hot keys [cite:doc-1].',
    "(the next claim is cited) [cite:doc-1].",
    # no marker anywhere
    "The next claim is not cited.",
    "the next words are not cited.",
    # the marker straight after the abbreviation (#453, #455, #457)
    "[cite:doc-1].",
    "[cite:doc-1]",
    "[cite:doc-1] The cause is unknown.",
    "[cite:doc-1] and the lab is in Canada.",
    "[cite:doc-1], and the lab is in Canada.",
    "[cite:doc-1] 3 replicas were lost.",
    "[cite:doc-1] (3 replicas were lost.)",
    "[cite:doc-1] The cause is known [cite:doc-1].",
]


def _rows() -> list[tuple[str, str]]:
    return [(claim, tail) for claim in CLAIMS for tail in TAILS]


@pytest.mark.parametrize("opener", OPENERS, ids=[ascii(o) for o in OPENERS])
def test_an_opener_never_changes_the_verdict_of_the_bare_sentence(opener: str) -> None:
    """The requirement in the issue, row by row: wrapped == bare."""
    differing = []
    for claim, tail in _rows():
        bare = f"{claim.format(o='')} {tail}"
        wrapped = f"{claim.format(o=opener)} {tail}"
        if _accepted(wrapped) != _accepted(bare):
            differing.append((_accepted(bare), bare, _accepted(wrapped), wrapped))
    assert not differing, differing


@pytest.mark.parametrize("opener", OPENERS, ids=[ascii(o) for o in OPENERS])
def test_an_opener_never_changes_where_the_sentences_are_cut(opener: str) -> None:
    """Stronger than the verdict: the same number of sentences, cut at the same words."""
    differing = []
    for claim, tail in _rows():
        bare = split_sentences(f"{claim.format(o='')} {tail}")
        wrapped = split_sentences(f"{claim.format(o=opener)} {tail}")
        # The opener's characters are removed from both sides: a tail may hold
        # a `(` too, and a format character beside a cut is absorbed by it.
        drop = str.maketrans("", "", opener)
        if [s.translate(drop) for s in wrapped] != [s.translate(drop) for s in bare]:
            differing.append((bare, wrapped))
    assert not differing, differing


# Claims whose bare form is cut into an uncited fragment whatever follows: a
# plain word, and a lone capital after an ordinary word (`by J.`).
ALWAYS_REFUSED = {
    "The cache is {o}warm.",
    "The book by J. {o}K.",
    "The book by {o}J. K.",
}


@pytest.mark.parametrize("claim", CLAIMS, ids=CLAIMS)
def test_the_table_exercises_both_verdicts_for_every_claim(claim: str) -> None:
    """A differential over rows that are all refused would prove nothing."""
    verdicts = {_accepted(f"{claim.format(o='')} {tail}") for tail in TAILS}
    assert verdicts == ({False} if claim in ALWAYS_REFUSED else {True, False})


def test_the_table_has_uncited_claims_that_differ_only_by_the_gate() -> None:
    """Both outcomes of a gate, on the same tail, in the bare form the oracle uses."""
    tail = "The next claim is cited [cite:doc-1]."
    assert not _accepted(f"The answer is no. {tail}")
    assert _accepted(f"The office is in the U.S. {tail}")  # the gap #191 records
    assert _accepted("The latency curve in Fig. 3 replicas were lost [cite:doc-1].")
    assert not _accepted("The answer is no. the next words are not cited.")


# The issue's own rows, and the same shape for other openers and classes.
NOW_ACCEPTED = [
    "Use a cache (e.g. Redis) for hot keys [cite:doc-1].",
    'The report by "Dr. Smith" was filed [cite:doc-1].',
    "The report by **Dr. Smith** was filed [cite:doc-1].",
    "The report (Dr. Smith, 2020) was filed [cite:doc-1].",
    "The central bank (U.S. Federal Reserve) set rates [cite:doc-1].",
    "The latency curve (Fig. 3) is flat [cite:doc-1].",
    "The report by “Dr. Smith” was filed [cite:doc-1].",
    "The report by _Dr. Smith_ was filed [cite:doc-1].",
    "The central bank [U.S. Federal Reserve] set rates [cite:doc-1].",
    "The store (St. Peter's Square) is open [cite:doc-1].",
    "The report (Dr. J. Smith, 2020) was filed [cite:doc-1].",
    "The form (Ms. Chen signed it) was filed [cite:doc-1].",
    "The vendor (Inc. or otherwise) reported a loss [cite:doc-1].",
    f"The report ({ZWSP}Dr. Smith) was filed [cite:doc-1].",
]


@pytest.mark.parametrize("text", NOW_ACCEPTED, ids=[ascii(t[:60]) for t in NOW_ACCEPTED])
def test_a_cited_sentence_with_a_wrapped_abbreviation_is_one_accepted_sentence(text: str) -> None:
    assert _accepted(text), split_sentences(text)
    assert split_sentences(text) == [text]


# An uncited claim in front of a cited sentence. Each is refused without the
# opener, so each must be refused with it.
STILL_REFUSED = [
    "The answer is (no. The next claim is cited [cite:doc-1].",
    'The answer is "no. The next claim is cited [cite:doc-1].',
    "The answer is **no. The next claim is cited [cite:doc-1].",
    "The latency is in (Fig. The next claim is cited [cite:doc-1].",
    "The p50 was 5 (ms. The next claim is cited [cite:doc-1].",
    "The latency is reported in (ms. The next claim is cited [cite:doc-1].",
    "The outage started at 5 (p.m. The next claim is cited [cite:doc-1].",
    "We support JSON, CSV, (etc. The next claim is cited [cite:doc-1].",
    "The method was introduced by Vaswani et (al. The next claim is cited [cite:doc-1].",
    "The vendor of record is Acme (Inc. The next claim is cited [cite:doc-1].",
    "The company was founded by John Smith (Jr. The next claim is cited [cite:doc-1].",
    "The chairman is Henry Ford (Sr. The next claim is cited [cite:doc-1].",
    "This is the latest (rev. The next claim is cited [cite:doc-1].",
    "The supplement contains vitamin (C. The next claim is cited [cite:doc-1].",
    # a lone capital outside a name context, before a capitalized word: `by J.
    # Smith` is cut at the initial today, and so is this
    "The report by (J. Smith) was filed [cite:doc-1].",
    # the marker after the wrapped abbreviation, then an uncited sentence (#455)
    "The answer is (no. [cite:doc-1] 3 replicas were lost.",
    "The office is in the (U.S. [cite:doc-1] The cause is unknown.",
]


@pytest.mark.parametrize("text", STILL_REFUSED, ids=[t[:60] for t in STILL_REFUSED])
def test_an_uncited_claim_behind_a_wrapped_abbreviation_is_still_refused(text: str) -> None:
    assert not _accepted(text), split_sentences(text)


# A lone capital before a LOWERCASE word is mid-clause since #472 ("caused by
# E. coli"). This row sat in `STILL_REFUSED` as a parity row: the bare form was
# cut at the initial then, so the wrapped one had to be. #472 changed the bare
# form on purpose, and the wrapped form still agrees with it.
@pytest.mark.parametrize("opener", ["", "(", '"', "**"])
def test_a_lone_capital_before_a_lowercase_word_is_read_alike_with_and_without_an_opener(
    opener: str,
) -> None:
    text = f"Pick {opener}A. first option [cite:doc-1]."
    assert _accepted(text), split_sentences(text)
    assert split_sentences(text) == [text]


# The token in front of `Sr.` decides title or suffix by its capital. With an
# opener on it the `(` was read as its first character, the suffix was taken
# for the title, and these were ACCEPTED before the fix while `Henry Ford Sr.`
# was refused.
PREVIOUS_TOKEN_FALSE_ACCEPTS = [
    "The chairman is (Ford Sr. The next claim is cited [cite:doc-1].",
    'The chairman is "Ford Sr. The next claim is cited [cite:doc-1].',
    "The chairman is **Ford Sr. The next claim is cited [cite:doc-1].",
]


@pytest.mark.parametrize("text", PREVIOUS_TOKEN_FALSE_ACCEPTS)
def test_a_suffix_after_a_wrapped_name_is_a_boundary_as_after_a_bare_name(text: str) -> None:
    assert not _accepted(text), split_sentences(text)


@pytest.mark.parametrize("opener", NOT_OPENERS, ids=[ascii(o) for o in NOT_OPENERS])
def test_a_character_outside_the_stated_population_is_read_as_before(opener: str) -> None:
    """Control: green before and after the fix. These tokens match nothing."""
    assert not _ends_in_abbreviation_token(f"The report by {opener}Dr.")
    assert not _accepted(f"The report by {opener}Dr. Smith was filed [cite:doc-1].")
    for text in NOW_ACCEPTED[:6]:  # the issue's own rows, with the `(`, `"` or `**` swapped
        for supported in ("(", '"', "**"):
            if supported in text:
                swapped = text.replace(supported, opener, 1)
                assert not _accepted(swapped), swapped


# The rows where the opener sits on the token whose period is in question.
# (An excluded character on the token in FRONT of `Sr.` is a different matter:
# that gate reads the first character's case and is not changed for them.)
CLAIMS_WRAPPING_THE_ABBREVIATION = [c for c in CLAIMS if c.rsplit(" ", 1)[-1].startswith("{o}")]


@pytest.mark.parametrize("opener", NOT_OPENERS, ids=[ascii(o) for o in NOT_OPENERS])
def test_an_excluded_character_never_turns_a_refused_sentence_into_an_accepted_one(
    opener: str,
) -> None:
    """Control: the issue's constraint for the characters left out.

    Their tokens match nothing, so the period in front of the tail is always a
    cut and the claim is only accepted when the marker is its own.
    """
    assert len(CLAIMS_WRAPPING_THE_ABBREVIATION) == 36
    newly_accepted = []
    for claim in CLAIMS_WRAPPING_THE_ABBREVIATION:
        for tail in TAILS:
            bare = f"{claim.format(o='')} {tail}"
            wrapped = f"{claim.format(o=opener)} {tail}"
            if _accepted(wrapped) and not _accepted(bare):
                newly_accepted.append((bare, wrapped))
    assert not newly_accepted, newly_accepted


@pytest.mark.parametrize("opener", NOT_OPENERS, ids=[ascii(o) for o in NOT_OPENERS])
def test_the_token_reader_leaves_an_excluded_character_in_place(opener: str) -> None:
    assert generator._abbreviation_core(f"{opener}Dr.") == f"{opener}Dr"


def test_a_format_character_after_the_token_in_front_is_read_as_nothing() -> None:
    """`Dr.<ZWSP> J. Smith` is the name context `Dr. J. Smith` is.

    The token in front of a lone capital is read by the same reader as the
    capital, which already drops a format character after the dot (#431).
    """
    for tail in TAILS:
        bare = f"The report by Dr. J. {tail}"
        assert _accepted(f"The report by Dr.{ZWSP} J. {tail}") == _accepted(bare), tail
    assert _accepted(f"The report by Dr.{ZWSP} J. Smith was filed [cite:doc-1].")


def test_the_supported_openers_are_the_stated_population() -> None:
    """Ps, Pi and Cf from the catalog, plus the four ASCII characters. Nothing else.

    Walks every codepoint of the running interpreter's Unicode tables, so a
    category gaining a member in a newer Unicode version cannot disagree.
    """
    wrong = []
    for codepoint in range(sys.maxunicode + 1):
        ch = chr(codepoint)
        expected = ch in "\"'*_" or unicodedata.category(ch) in {"Ps", "Pi", "Cf"}
        # `.` is the one other character the reader removes, from the END.
        if ch != "." and (generator._abbreviation_core(f"{ch}Dr.") == "Dr") != expected:
            wrong.append(hex(codepoint))
    assert not wrong, wrong[:20]


FOLLOWINGS = ["", "The next claim.", "the same clause.", "3 replicas.", "[cite:doc-1].", "(aside)"]
FRONTS = ["", "word ", "Word ", "5 ", "Dr. ", "J. "]


@pytest.mark.parametrize("opener", OPENERS, ids=[ascii(o) for o in OPENERS])
def test_both_lookups_read_every_abbreviation_the_same_with_and_without_an_opener(
    opener: str,
) -> None:
    """Every `_ABBREVIATIONS` entry and every capital initial, in three casings.

    `_ends_with_abbreviation` and `_ends_in_abbreviation_token` each read the
    last token. A fix in one and not the other is how #455 happened.
    """
    entries = sorted(_ABBREVIATIONS) + ["j", "a", "warm"]
    differing = []
    for entry in entries:
        for token in {entry, entry.capitalize(), entry.upper()}:
            for front in FRONTS:
                bare, wrapped = f"{front}{token}.", f"{front}{opener}{token}."
                if _ends_in_abbreviation_token(wrapped) != _ends_in_abbreviation_token(bare):
                    differing.append(("token", bare, wrapped))
                for following in FOLLOWINGS:
                    if _ends_with_abbreviation(wrapped, following) != _ends_with_abbreviation(
                        bare, following
                    ):
                        differing.append(("gate", bare, wrapped, following))
    assert not differing, differing


def test_the_closing_side_is_not_read_by_this_fix() -> None:
    """Control: a closer after the dot leaves the token unmatched, as before."""
    assert not _ends_in_abbreviation_token("several formats (JSON, CSV, etc.)")
    assert not _ends_in_abbreviation_token("The report by (Dr.)")
    assert not _accepted("It accepts several formats (JSON, CSV, etc.) as input [cite:doc-1].")
    assert not _accepted("The vendor (Acme Inc.) reported a loss [cite:doc-1].")


def test_the_token_reader_leaves_a_closer_after_the_dot_in_place() -> None:
    assert generator._abbreviation_core("etc.)") == "etc.)"
    assert generator._abbreviation_core("(Dr.)") == "Dr.)"
