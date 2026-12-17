"""An uncited claim ending in `Jr.` / `Sr.` or a lowercase `rev.` rode on the next citation (#452).

`split_sentences` merges a fragment into the next when it ends in a known
abbreviation. Six subsets of `_ABBREVIATIONS` had been given a discriminator
because the abbreviation also spells something that ends a claim (#130, #139,
#152, #154, #156, #190). The entries filed under "Titles" had none:

- `jr` and `sr` are name suffixes. A suffix ends a name the way `Inc.` ends a
  company, so "The company was founded by John Smith Jr." is an ordinary claim
  ending, and it merged into the next sentence and passed on its marker.
- `rev`, `rep`, `gen`, `sen`, `prof` (and `dr`, `mr`, `mrs`) are titles when
  capitalized and ordinary words when not. The list is matched
  case-insensitively, so "This is the latest rev." merged as well.

Measured on `main` 3d3c98c: every row marked `REFUSE` in `SUFFIX_CASES` and
`LOWERCASE_WORD_CASES` below was accepted.

One two-sided table per rule, driven through the real `enforce_citations`, in
the shape of `tests/test_citation_org_suffix_boundary.py`. `REFUSE` means an
**uncited** claim ends there and must not ride on the next sentence's marker;
`ACCEPT` means the text is one cited claim.
"""

from __future__ import annotations

import pytest

from rag_kit.generator import (
    _ABBREVIATIONS,
    _ATTRIBUTION_ABBREVIATIONS,
    _ENUMERATION_ABBREVIATIONS,
    _NAME_SUFFIX_ABBREVIATIONS,
    _NUMERIC_REFERENCE_ABBREVIATIONS,
    _ORG_SUFFIX_ABBREVIATIONS,
    _TIME_ABBREVIATIONS,
    _TITLE_ABBREVIATIONS,
    _UNIT_COLLISION_ABBREVIATIONS,
    CitationError,
    enforce_citations,
    split_sentences,
)
from rag_kit.retriever import RetrievalResult

REFUSE = "refuse"
ACCEPT = "accept"

#: The sentence an uncited claim would ride on. Starts with a capital, so under
#: the follow-on discriminator it is an unambiguous new sentence.
CITED_NEXT = "The filing was made in 2020 [cite:doc-1]."


@pytest.fixture
def retrieved() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1}
        )
    ]


def _verdict(text: str, retrieved: list[RetrievalResult]) -> str:
    try:
        enforce_citations(text, retrieved)
    except CitationError:
        return REFUSE
    return ACCEPT


def _ids(cases: list[tuple[str, str]]) -> list[str]:
    return [text[:48] for _want, text in cases]


# --- name suffixes -----------------------------------------------------------

SUFFIX_CASES = [
    # An uncited claim that ends in a name. Accepted before the fix.
    (REFUSE, f"The company was founded by John Smith Jr. {CITED_NEXT}"),
    (REFUSE, f"The chairman is Henry Ford Sr. {CITED_NEXT}"),
    (REFUSE, f"It was signed by Martin Luther King, Jr. {CITED_NEXT}"),
    (REFUSE, f"The suffix printed on the form is JR. {CITED_NEXT}"),
    (REFUSE, "The patent names Robert Downey Jr. 2020 was the filing year [cite:doc-1]."),
    (REFUSE, "The company was founded by John Smith Jr."),
    # Mid-clause: a lowercase continuation, so one cited claim.
    (ACCEPT, "John Smith Jr. founded the company in 2020 [cite:doc-1]."),
    (ACCEPT, "Henry Ford Sr. and Henry Ford Jr. filed it in 2020 [cite:doc-1]."),
    (ACCEPT, "The filing by John Smith Jr. was made in 2020 [cite:doc-1]."),
    # A comma or a possessive after the suffix never reaches the abbreviation
    # check: the token does not end in a period.
    (ACCEPT, "John Smith Jr., the founder, filed it in 2020 [cite:doc-1]."),
    (ACCEPT, "John Smith Jr.'s filing was made in 2020 [cite:doc-1]."),
    # The cited claim itself may end in the suffix.
    (ACCEPT, "The company was founded by John Smith Jr. [cite:doc-1]."),
]


@pytest.mark.parametrize(("want", "text"), SUFFIX_CASES, ids=_ids(SUFFIX_CASES))
def test_name_suffix_is_a_boundary_unless_the_clause_continues(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


SR_TITLE_CASES = [
    # "Sr." before a capitalized name is a title. It does not follow a
    # capitalized name word, which is what tells it from the suffix.
    (ACCEPT, "It was filed by Sr. Maria in 2020 [cite:doc-1]."),
    (ACCEPT, "Sr. Maria filed it in 2020 [cite:doc-1]."),
    (ACCEPT, f"{CITED_NEXT} Sr. Maria confirmed it [cite:doc-1]."),
    # After a capitalized name word it is the suffix, and a boundary.
    (REFUSE, f"The chairman is Henry Ford Sr. {CITED_NEXT}"),
    (REFUSE, f"The chairman is Henry Ford, Sr. {CITED_NEXT}"),
    # A lowercase "sr." is not the title.
    (REFUSE, f"The grade on the form is sr. {CITED_NEXT}"),
    # "Jr." has no title sense, so the same position is a boundary.
    (REFUSE, f"It was filed by Jr. {CITED_NEXT}"),
]


@pytest.mark.parametrize(("want", "text"), SR_TITLE_CASES, ids=_ids(SR_TITLE_CASES))
def test_sr_keeps_its_title_sense_when_it_does_not_follow_a_name(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


# --- titles: the capitalized title against the lowercase word ----------------

LOWERCASE_WORD_CASES = [
    # The word sense ends an uncited claim. Accepted before the fix.
    (REFUSE, f"This is the latest rev. {CITED_NEXT}"),
    (REFUSE, f"Ask your sales rep. {CITED_NEXT}"),
    (REFUSE, f"The console is next gen. {CITED_NEXT}"),
    (REFUSE, f"The course is taught by the prof. {CITED_NEXT}"),
    (REFUSE, f"The bill was read by the sen. {CITED_NEXT}"),
    (REFUSE, f"He is addressed as mr. {CITED_NEXT}"),
    (REFUSE, f"She holds the title of dr. {CITED_NEXT}"),
    (REFUSE, f"The form was signed by the mrs. {CITED_NEXT}"),
    (REFUSE, "This is the latest rev."),
    # A lowercase title mid-clause still reads as one sentence.
    (ACCEPT, "The report by dr. smith was filed in 2020 [cite:doc-1]."),
    (ACCEPT, "The latest rev. of the filing was made in 2020 [cite:doc-1]."),
    (ACCEPT, "Your sales rep. filed it in 2020 [cite:doc-1]."),
]


@pytest.mark.parametrize(("want", "text"), LOWERCASE_WORD_CASES, ids=_ids(LOWERCASE_WORD_CASES))
def test_lowercase_title_word_is_a_boundary_unless_the_clause_continues(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


CAPITALIZED_TITLE_CASES = [
    "Dr. Smith filed it in 2020 [cite:doc-1].",
    "Mr. Smith and Mrs. Jones filed it in 2020 [cite:doc-1].",
    "Rev. Jackson filed it in 2020 [cite:doc-1].",
    "Prof. Lee and Sen. Warren filed it in 2020 [cite:doc-1].",
    "It was filed by Gen. Milley and Rep. Lewis in 2020 [cite:doc-1].",
    "It was filed by Dr. J. K. Smith in 2020 [cite:doc-1].",
    "DR. SMITH FILED IT IN 2020 [cite:doc-1].",
]


@pytest.mark.parametrize("text", CAPITALIZED_TITLE_CASES, ids=lambda t: t[:48])
def test_control_capitalized_title_before_a_name_is_still_one_sentence(
    text: str, retrieved: list[RetrievalResult]
) -> None:
    """Green before and after: the #110 behaviour the gate must not disturb."""
    assert _verdict(text, retrieved) == ACCEPT
    assert len(split_sentences(text)) == 1


# --- what the two rules cost, pinned so it is a recorded fact ----------------

ACCEPTED_COSTS = [
    # A capitalized continuation after a suffix reads as a boundary, so a name
    # that is part of a longer proper noun splits. A correctly cited sentence
    # is refused. False-refusing is the direction this module has chosen every
    # time (#126); these rows are here so the cost is visible.
    "Martin Luther King Jr. Day was first observed in 1986 [cite:doc-1].",
    "The Harry Connick Jr. Trio recorded it in 2020 [cite:doc-1].",
    # The lowercase word before a digit or a capital.
    "The change is described in rev. 3 of the filing [cite:doc-1].",
    "The console is a next gen. PlayStation released in 2020 [cite:doc-1].",
]


@pytest.mark.parametrize("text", ACCEPTED_COSTS, ids=lambda t: t[:48])
def test_the_false_refusals_these_rules_accept(text: str, retrieved: list[RetrievalResult]) -> None:
    assert _verdict(text, retrieved) == REFUSE


# --- neighbours that must not move -------------------------------------------

NEIGHBOUR_CASES = [
    (REFUSE, f"The vendor of record is Acme Inc. {CITED_NEXT}"),
    (ACCEPT, "Acme Inc. reported a loss in 2020 [cite:doc-1]."),
    (REFUSE, f"The method is from Vaswani et al. {CITED_NEXT}"),
    (REFUSE, f"The p50 was 5 ms. {CITED_NEXT}"),
    (ACCEPT, "Ms. Chen filed it in 2020 [cite:doc-1]."),
    # #191's recorded gap, unchanged: still the leaky behaviour.
    (ACCEPT, f"The office is on Main St. {CITED_NEXT}"),
    (ACCEPT, f"The company is headquartered in the U.S. {CITED_NEXT}"),
    (ACCEPT, "St. Peter's Basilica was completed in 1626 [cite:doc-1]."),
    # The clause-introducing Latin abbreviations stay unconditional.
    (ACCEPT, "It supports several formats, e.g. JSON and CSV [cite:doc-1]."),
    (ACCEPT, "The result, cf. Smith 2019, was filed in 2020 [cite:doc-1]."),
]


@pytest.mark.parametrize(("want", "text"), NEIGHBOUR_CASES, ids=_ids(NEIGHBOUR_CASES))
def test_control_other_abbreviations_behave_as_before(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


# --- every entry has a discriminator, or a recorded reason for having none ---

#: Entries `_ends_with_abbreviation` still merges unconditionally, and why.
UNCONDITIONAL = {
    # They introduce a clause and are commonly followed by a capitalized
    # example, so a follow-on gate would split them (see the comment above
    # `_ATTRIBUTION_ABBREVIATIONS`).
    "e.g": "introduces a clause",
    "i.e": "introduces a clause",
    "cf": "introduces a reference",
    "vs": "joins two operands",
    "viz": "introduces a clause",
    # #191: the attributive sense takes a capitalized continuation ("U.S.
    # Congress", "St. Peter"), so no follow-on signal separates the senses.
    # A known false-accept, pinned in tests/test_citation_org_suffix_boundary.py.
    "u.s": "#191",
    "u.k": "#191",
    "u.n": "#191",
    "e.u": "#191",
    "st": "#191",
}

GATED_SUBSETS = [
    _NUMERIC_REFERENCE_ABBREVIATIONS,
    _UNIT_COLLISION_ABBREVIATIONS,
    _TIME_ABBREVIATIONS,
    _ENUMERATION_ABBREVIATIONS,
    _ATTRIBUTION_ABBREVIATIONS,
    _ORG_SUFFIX_ABBREVIATIONS,
    _NAME_SUFFIX_ABBREVIATIONS,
    _TITLE_ABBREVIATIONS,
]


def test_every_abbreviation_is_gated_or_listed_as_unconditional() -> None:
    """A new entry has to pick one: a discriminator, or a written reason.

    `jr` and `sr` sat in `_ABBREVIATIONS` under a "Titles" heading with neither
    for seven rounds of this same fix, because nothing compared the list with
    the subsets.
    """
    gated = frozenset().union(*GATED_SUBSETS)
    assert gated | UNCONDITIONAL.keys() == _ABBREVIATIONS
    assert not gated & UNCONDITIONAL.keys()


def test_gated_subsets_do_not_overlap() -> None:
    """`_ends_with_abbreviation` checks them in order; an entry in two would take the first."""
    seen: set[str] = set()
    for subset in GATED_SUBSETS:
        assert not seen & subset
        seen |= subset
