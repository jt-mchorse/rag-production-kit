"""A cited claim ending in a gated abbreviation was refused (#453).

The system prompt asks for a marker at the end of every sentence. After an
abbreviation that is "The outage started at 5 p.m. [cite:doc-1]." Each gate in
`_ends_with_abbreviation` treats the abbreviation's period as a sentence
boundary unless a lowercase letter (or a digit, or a name) follows, and a `[`
is none of those. So the claim was cut from its own marker, the first fragment
had no marker, and a fully cited answer was refused.

Measured on `main` 3d3c98c: every `ACCEPT` row of `OWN_MARKER_CASES` except
the two marked as controls was refused.

The gates exist to stop an uncited claim riding on the NEXT sentence's marker.
`NEXT_SENTENCE_CASES` holds that side: what follows the marker is still asked
of the gate, so a new sentence after it needs a marker of its own.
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
    return [text[:52] for _want, text in cases]


OWN_MARKER_CASES = [
    # One row per gated subset: time, enumeration, attribution, company suffix,
    # unit, numeric reference, name suffix, lowercase title word, lone capital.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1]."),
    (ACCEPT, "The standup is at 9 a.m. [cite:doc-1]."),
    (ACCEPT, "We support JSON, CSV, etc. [cite:doc-1]."),
    (ACCEPT, "The method is from Vaswani et al. [cite:doc-1]."),
    (ACCEPT, "The vendor of record is Acme Inc. [cite:doc-1]."),
    (ACCEPT, "The parent company is Acme Holdings Ltd. [cite:doc-1]."),
    (ACCEPT, "The p50 was 5 ms. [cite:doc-1]."),
    (ACCEPT, "The answer is no. [cite:doc-1]."),
    (ACCEPT, "The company was founded by John Smith Jr. [cite:doc-1]."),
    (ACCEPT, "This is the latest rev. [cite:doc-1]."),
    (ACCEPT, "The dose is vitamin C. [cite:doc-1]."),
    # Without the sentence's own final period, and with two markers.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1]"),
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1] [cite:doc-2]."),
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1][cite:doc-2]."),
    # The sentence goes on after the marker.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1] and ended at 6 p.m. [cite:doc-2]."),
    # Two cited sentences, the first ending in the abbreviation.
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1]. The cause was a deploy [cite:doc-2]."),
    (ACCEPT, "The outage started at 5 p.m. [cite:doc-1] The cause was a deploy [cite:doc-2]."),
    # Controls, accepted before and after: no abbreviation, and an ungated one.
    (ACCEPT, "The outage started at noon [cite:doc-1]."),
    (ACCEPT, "The office is in the U.S. [cite:doc-1]."),
]


@pytest.mark.parametrize(("want", "text"), OWN_MARKER_CASES, ids=_ids(OWN_MARKER_CASES))
def test_marker_after_an_abbreviation_cites_the_claim_in_front_of_it(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


NEXT_SENTENCE_CASES = [
    # The false-accept each gate was added for: still refused.
    (REFUSE, "The outage started at 5 p.m. The cause was a deploy [cite:doc-1]."),
    (REFUSE, "We support JSON, CSV, etc. The cause was a deploy [cite:doc-1]."),
    (REFUSE, "The vendor of record is Acme Inc. The cause was a deploy [cite:doc-1]."),
    (REFUSE, "The dose is vitamin C. The cause was a deploy [cite:doc-1]."),
    # A new sentence after the marker has no marker of its own. With the
    # sentence period, and without it: the gate is asked about what follows
    # the marker, and a capital there starts a sentence.
    (REFUSE, "The outage started at 5 p.m. [cite:doc-1]. The cause is unknown."),
    (REFUSE, "The outage started at 5 p.m. [cite:doc-1] The cause is unknown."),
    (REFUSE, "We support JSON, CSV, etc. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The vendor of record is Acme Inc. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The company was founded by John Smith Jr. [cite:doc-1] The cause is unknown."),
    (REFUSE, "The dose is vitamin C. [cite:doc-1] The cause is unknown."),
    # Control, refused before and after: an ordinary sentence whose marker
    # comes after its period and a space is not an abbreviation question.
    (REFUSE, "The outage started at noon. [cite:doc-1]."),
    (REFUSE, "The outage started at noon. [cite:doc-1] The cause was a deploy [cite:doc-2]."),
]


@pytest.mark.parametrize(("want", "text"), NEXT_SENTENCE_CASES, ids=_ids(NEXT_SENTENCE_CASES))
def test_a_sentence_after_the_marker_still_needs_its_own(
    want: str, text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _verdict(text, retrieved) == want


def test_the_marker_stays_with_the_claim_and_the_next_sentence_is_cut_after_it() -> None:
    text = "The outage started at 5 p.m. [cite:doc-1] The cause was a deploy [cite:doc-2]."
    assert split_sentences(text) == [
        "The outage started at 5 p.m. [cite:doc-1]",
        "The cause was a deploy [cite:doc-2].",
    ]


def test_a_lowercase_continuation_after_the_marker_is_one_sentence() -> None:
    text = "The outage started at 5 p.m. [cite:doc-1] and ended at 6 p.m. [cite:doc-2]."
    assert split_sentences(text) == [text]


def test_control_marker_inside_the_sentence_is_untouched() -> None:
    """Green before and after: no abbreviation, so the merge pass is not involved."""
    text = "The outage started at noon [cite:doc-1]. The cause was a deploy [cite:doc-2]."
    assert split_sentences(text) == [
        "The outage started at noon [cite:doc-1].",
        "The cause was a deploy [cite:doc-2].",
    ]
