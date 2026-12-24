"""An uncited claim ending in a lone capital after `vs.` / `e.g.` rode on the next citation (#470).

A lone capital with a period is a sentence end ("vitamin C.", #126) unless it
is a name's initial ("Dr. J. Smith"). The rule said "preceded by a title
abbreviation" and tested the whole of `_ABBREVIATIONS`, so every entry made a
name context: "We compared vitamin A vs. C." merged into the next sentence and
passed on its marker. The test also never asked whether the token in front was
written as an abbreviation, so the bare words did the same ("A vs C.", "They
are Gen Z.", "The board is Rev C.").

Measured on `main` f27b49c: every row of `ISSUE_ROWS` except the first, and
every row of `BARE_WORD_ROWS`, was accepted.

The tables run through the real `enforce_citations`. `REFUSE` means an
**uncited** claim ends at the capital and must not ride on the next sentence's
marker; `ACCEPT` means the text is one cited claim.
"""

from __future__ import annotations

import pytest

from rag_kit import generator
from rag_kit.generator import (
    _ABBREVIATIONS,
    _TITLE_ABBREVIATIONS,
    CitationError,
    _ends_with_abbreviation,
    enforce_citations,
    split_sentences,
)
from rag_kit.retriever import RetrievalResult

REFUSE = "refuse"
ACCEPT = "accept"

#: The sentence an uncited claim would ride on.
CITED_NEXT = "The filing was made in 2020 [cite:doc-1]."

RETRIEVED = [
    RetrievalResult(external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1})
]


def _verdict(text: str) -> str:
    try:
        enforce_citations(text, RETRIEVED)
    except CitationError:
        return REFUSE
    return ACCEPT


# --- the issue's rows ---------------------------------------------------------

ISSUE_ROWS = [
    "The best source is vitamin C.",  # #126: refused on main too (the control)
    "We compared vitamin A vs. C.",
    "Pick the first option, i.e. A.",
    "Use a drive letter, e.g. C.",
    "See the other grade, cf. B.",
    "There is one option left, viz. B.",
]


@pytest.mark.parametrize("claim", ISSUE_ROWS)
def test_uncited_claim_ending_in_a_capital_after_an_abbreviation_is_refused(claim: str) -> None:
    text = f"{claim} {CITED_NEXT}"
    assert split_sentences(text) == [claim, CITED_NEXT]
    assert _verdict(text) == REFUSE


BARE_WORD_ROWS = [
    "We compared vitamin A vs C.",
    "They are Gen Z.",
    "The board is Rev C.",
    "The curve is in fig C.",
    "We shipped rev C.",
    "The route is US highway no C.",
    "The acronym is MS C.",
]


@pytest.mark.parametrize("claim", BARE_WORD_ROWS)
def test_a_word_that_only_spells_an_abbreviation_is_no_name_context(claim: str) -> None:
    text = f"{claim} {CITED_NEXT}"
    assert split_sentences(text) == [claim, CITED_NEXT]
    assert _verdict(text) == REFUSE


# --- every entry of `_ABBREVIATIONS` as the token in front of the capital -----

#: The spellings that make a name context, written out rather than computed:
#: a title in title case, with or without its period, except `Rev` and `Gen`,
#: which need the period ("Gen Z.", "Rev C." end claims).
NAME_CONTEXT_FORMS = frozenset(
    {
        "Dr.", "Dr", "Mr.", "Mr", "Mrs.", "Mrs", "Ms.", "Ms", "Prof.", "Prof",
        "Sen.", "Sen", "Rep.", "Rep", "St.", "St", "Sr.", "Sr", "Rev.", "Gen.",
    }
)  # fmt: skip


def _spellings(entry: str) -> list[str]:
    """Lowercase, title case and capitals, each with and without the period."""
    cases = dict.fromkeys((entry, entry.capitalize(), entry.upper()))
    return [f"{case}{dot}" for case in cases for dot in (".", "")]


ALL_FORMS = [form for entry in sorted(_ABBREVIATIONS) for form in _spellings(entry)]
OTHER_FORMS = [form for form in ALL_FORMS if form not in NAME_CONTEXT_FORMS]


def test_the_table_walks_every_abbreviation_and_every_name_context_form() -> None:
    assert len(ALL_FORMS) == len(_ABBREVIATIONS) * 6
    assert set(ALL_FORMS) >= NAME_CONTEXT_FORMS
    assert {form.rstrip(".").lower() for form in NAME_CONTEXT_FORMS} == (
        generator._NAME_CONTEXT_TITLES
    )


@pytest.mark.parametrize("form", OTHER_FORMS)
def test_a_capital_after_any_other_token_ends_the_claim(form: str) -> None:
    """`We chose vs. C.` is uncited, whichever entry and spelling stands in for `vs.`."""
    assert _verdict(f"We chose {form} C. {CITED_NEXT}") == REFUSE
    assert not _ends_with_abbreviation(f"We chose {form} C.", CITED_NEXT)


@pytest.mark.parametrize("form", sorted(NAME_CONTEXT_FORMS))
def test_an_initial_after_a_title_stays_in_its_sentence(form: str) -> None:
    text = f"The report by {form} J. Smith was filed [cite:doc-1]."
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


# --- names the rule keeps, and the costs it accepts ---------------------------

KEPT_NAMES = [
    "Dr. J. Smith wrote it [cite:doc-1].",
    "The report (Dr. J. Smith) was filed [cite:doc-1].",  # #459
    'The report by "Dr. J. Smith" was filed [cite:doc-1].',
    "The report by **Dr. J. Smith** was filed [cite:doc-1].",
    "It was filed by Dr. J. K. Smith in 2020 [cite:doc-1].",  # initial after initial
    "The church of St. J. Vianney is old [cite:doc-1].",
    "It was signed by Sr. M. Teresa [cite:doc-1].",
    "The letter from Ms. A. Lee was filed [cite:doc-1].",
    "The sermon by Rev. M. King was recorded [cite:doc-1].",
    "The order from Gen. G. Patton was filed [cite:doc-1].",
]


@pytest.mark.parametrize("text", KEPT_NAMES)
def test_control_a_title_and_initial_is_still_one_sentence(text: str) -> None:
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


def test_accepted_cost_an_initial_after_a_latin_marker_is_cut() -> None:
    """Nothing separates `e.g. J. Smith` from `e.g. C. The ...`, so both are a boundary."""
    for text in (
        "See e.g. J. Smith's paper [cite:doc-1].",
        "Roe vs. J. Doe was decided in 2020 [cite:doc-1].",
        "The proof, cf. A. Turing, was filed [cite:doc-1].",
        "The U.S. S. Enterprise was launched [cite:doc-1].",
    ):
        assert _verdict(text) == REFUSE, text


def test_recorded_gap_a_claim_ending_in_a_title_and_a_capital_still_merges() -> None:
    """`Dr. C.` cannot be told from `Dr. J.`: keeping the name keeps this.

    Unchanged from `main`. The realistic form is a revision letter written with
    the period, "Rev. C."; the bare "Rev C." is refused (`BARE_WORD_ROWS`).
    """
    assert _verdict(f"The board is Rev. C. {CITED_NEXT}") == ACCEPT
    assert _verdict(f"The patient saw Dr. C. {CITED_NEXT}") == ACCEPT


def test_control_an_initial_with_no_title_in_front_is_cut_as_before() -> None:
    """`J.` after an ordinary word, or opening the text, never had a name context."""
    assert _verdict("J. K. Rowling wrote it [cite:doc-1].") == REFUSE
    assert _verdict("The book by J. K. Rowling was filed [cite:doc-1].") == REFUSE


# --- the set, and the rule that reads it --------------------------------------


def test_the_name_context_set_is_what_its_comment_says() -> None:
    """The titles, plus `ms`, `st` and `sr`; never a suffix, a Latin marker or a place."""
    titles = generator._NAME_CONTEXT_TITLES
    assert titles == _TITLE_ABBREVIATIONS | {"ms", "st", "sr"}
    assert titles < _ABBREVIATIONS
    assert {"rev", "gen"} == generator._NAME_CONTEXT_NEEDS_PERIOD
    assert titles > generator._NAME_CONTEXT_NEEDS_PERIOD
    assert not titles & {"jr", "vs", "e.g", "i.e", "cf", "viz", "u.s", "u.k", "u.n", "e.u"}


IS_NAME_CONTEXT = [
    ("Dr.", True),
    ("Dr", True),
    ("(Dr.", True),
    ('"Dr.', True),
    ("**Dr.", True),
    ("Dr.​", True),
    ("J.", True),
    ("(J.", True),
    ("Gen.", True),
    ("Gen.​", True),
    ("Gen", False),
    ("Rev", False),
    ("dr.", False),
    ("DR.", False),
    ("dR.", False),
    ("vs.", False),
    ("e.g.", False),
    ("U.S.", False),
    ("Jr.", False),
    ("by", False),
    ("j.", False),
    ("", False),
    (".", False),
    ("(", False),
]


@pytest.mark.parametrize(
    ("token", "want"), IS_NAME_CONTEXT, ids=[ascii(t) for t, _ in IS_NAME_CONTEXT]
)
def test_is_name_context(token: str, want: bool) -> None:
    assert generator._is_name_context(token) is want
