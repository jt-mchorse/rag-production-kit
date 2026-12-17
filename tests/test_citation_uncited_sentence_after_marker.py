"""An uncited sentence after an abbreviation's marker was accepted (#455).

#453 made a marker that directly follows an abbreviation belong to the claim in
front of it, and asked `_ends_with_abbreviation` about the text after the
marker. That gate does not always answer "lowercase continuation or boundary":

- for `no.`, `fig.`, `vol.`, `eq.`, `pp.` a following digit means "same
  sentence" (the `No. 5` sense), so `... is no. [cite:doc-1] 3 replicas were
  lost.` was one cited sentence. Every `REGRESSION_CASES` row was refused
  before #453's fix and accepted on `main` 52db77e;
- for the entries with no gate (`U.S.`, `St.`, `e.g.`, a capitalized `Dr.`)
  anything means "same sentence". The `UNGATED_CASES` rows were accepted
  before and after #453's fix.

Neither reading can occur across a marker, so after the marker only nothing or
a lowercase continuation is the same sentence.
"""

from __future__ import annotations

import pytest

from rag_kit.generator import CitationError, enforce_citations, split_sentences
from rag_kit.retriever import RetrievalResult

REFUSE = "refuse"
ACCEPT = "accept"


@pytest.fixture
def retrieved() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1}
        ),
        RetrievalResult(
            external_id="doc-2", text="u", metadata={}, fused_score=0.8, ranks={"dense": 2}
        ),
    ]


def _verdict(text: str, retrieved: list[RetrievalResult]) -> str:
    try:
        enforce_citations(text, retrieved)
    except CitationError:
        return REFUSE
    return ACCEPT


def _ids(cases: list[tuple[str, str]]) -> list[str]:
    return [text[:60] for _want, text in cases]


REGRESSION_CASES = [
    # One row per numeric-reference abbreviation; the first three are the
    # issue's own inputs.
    (REFUSE, "The answer is no. [cite:doc-1] 3 replicas were lost."),
    (REFUSE, "The trend is shown in the latest fig. [cite:doc-1] 40% of users churned."),
    (REFUSE, "The fix shipped in the second vol. [cite:doc-1] 12 customers were affected."),
    (REFUSE, "The derivation is in the second eq. [cite:doc-1] 3 terms cancel."),
    (REFUSE, "The summary runs to 12 pp. [cite:doc-1] 40 tables follow."),
    # Two markers, a capitalized token, and no space between marker and digit.
    (REFUSE, "The answer is no. [cite:doc-1] [cite:doc-2] 3 replicas were lost."),
    (REFUSE, "The answer is No. [cite:doc-1] 3 replicas were lost."),
    (REFUSE, "The answer is no. [cite:doc-1]3 replicas were lost."),
]


@pytest.mark.parametrize(("want", "text"), REGRESSION_CASES, ids=_ids(REGRESSION_CASES))
def test_a_digit_initial_sentence_after_the_marker_needs_its_own(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


UNGATED_CASES = [
    (REFUSE, "The office is in the U.S. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The office is on Main St. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The office is in the U.S. [cite:doc-1] 3 replicas were lost."),
    (REFUSE, "It was reviewed by the Dr. [cite:doc-1] The cause is unknown."),
    (REFUSE, "It supports many formats, e.g. [cite:doc-1] The cause is unknown."),
    # A lone capital in a name context is ungated too.
    (REFUSE, "It was written by Dr. J. [cite:doc-1] The cause is unknown."),
]


@pytest.mark.parametrize(("want", "text"), UNGATED_CASES, ids=_ids(UNGATED_CASES))
def test_a_sentence_after_an_ungated_abbreviations_marker_needs_its_own(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


CONTROL_CASES = [
    # Every row has the same verdict on `main` 52db77e and after the fix.
    # #453: the marker cites the claim in front of it.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1]."),
    (ACCEPT, "The answer is no. [cite:doc-1]."),
    (ACCEPT, "The trend is shown in the latest fig. [cite:doc-1]."),
    (ACCEPT, "The office is in the U.S. [cite:doc-1]."),
    (ACCEPT, "The office is on Main St. [cite:doc-1]"),
    # #453: a lowercase continuation after the marker is the same sentence.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1] and ended at 6 p.m. [cite:doc-2]."),
    (ACCEPT, "The office is in the U.S. [cite:doc-1] and the lab is in Canada [cite:doc-2]."),
    (ACCEPT, "The office is in the U.S. [cite:doc-1] and the lab is in Canada."),
    # The sentence after the marker is cited, so it is accepted either way.
    (ACCEPT, "The answer is no. [cite:doc-1] 3 replicas were lost [cite:doc-2]."),
    (ACCEPT, "The office is in the U.S. [cite:doc-1] The cause was a deploy [cite:doc-2]."),
    # No marker in between: the numeric and attributive senses are untouched.
    (ACCEPT, "The trend is shown in fig. 3 of the report [cite:doc-1]."),
    (ACCEPT, "The defect is tracked as no. 5 in the log [cite:doc-1]."),
    (ACCEPT, "The U.S. Federal Reserve raised rates [cite:doc-1]."),
    (ACCEPT, "The church is named for St. Peter [cite:doc-1]."),
    (ACCEPT, "The report was written by Dr. Smith [cite:doc-1]."),
    # The gap #191 recorded (no marker between the two sentences) is not
    # closed here.
    (ACCEPT, "The office is in the U.S. The cause was a deploy [cite:doc-1]."),
    # Already refused: a capital after a gated abbreviation's marker, and a
    # lowercase letter the gate itself still reads as a boundary.
    (REFUSE, "The answer is no. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The outage started at 5 p.m. [cite:doc-1] 3 replicas were lost."),
    (REFUSE, "The p50 was 5 ms. [cite:doc-1] the cause is unknown."),
    (REFUSE, "The answer is no. [cite:doc-1] the cause is unknown."),
]


@pytest.mark.parametrize(("want", "text"), CONTROL_CASES, ids=_ids(CONTROL_CASES))
def test_control_verdicts_the_fix_does_not_change(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


def test_the_digit_initial_sentence_is_cut_after_the_marker() -> None:
    text = "The answer is no. [cite:doc-1] 3 replicas were lost."
    assert split_sentences(text) == ["The answer is no. [cite:doc-1]", "3 replicas were lost."]


def test_the_capitalized_sentence_is_cut_after_an_ungated_abbreviations_marker() -> None:
    text = "The office is in the U.S. [cite:doc-1] The cause is unknown."
    assert split_sentences(text) == [
        "The office is in the U.S. [cite:doc-1]",
        "The cause is unknown.",
    ]


def test_control_a_lowercase_continuation_after_an_ungated_marker_is_one_sentence() -> None:
    """Green before and after: the continuation rule #453 stated."""
    text = "The office is in the U.S. [cite:doc-1] and the lab is in Canada [cite:doc-2]."
    assert split_sentences(text) == [text]
