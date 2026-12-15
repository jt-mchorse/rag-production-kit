"""A punctuation-led lowercase continuation after an abbreviation's marker (#457).

#456 made text after a marker run that follows an abbreviation join the cited
claim only when its first CHARACTER was lowercase. `The office is in the U.S.
[cite:doc-1], and the lab is in Canada.` then split into a cited claim and an
"uncited sentence" `, and the lab is in Canada.`, and a fully cited answer was
refused. The continuation is now read from the first letter or digit.

`RESTORED` rows were accepted before #456 and refused on 8ba4cb3. `GATED` rows
end in a gated abbreviation (`p.m.`, `Inc.`) and were refused since #454 for
the same reason. `STILL_REFUSED` rows keep #455's fix: a capital or a digit
behind the punctuation is a new sentence and needs its own marker.
"""

from __future__ import annotations

import pytest

from rag_kit.generator import CitationError, enforce_citations, split_sentences
from rag_kit.retriever import RetrievalResult


@pytest.fixture
def retrieved() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1}
        )
    ]


def _accepted(text: str, retrieved: list[RetrievalResult]) -> bool:
    try:
        enforce_citations(text, retrieved)
    except CitationError:
        return False
    return True


RESTORED = [
    "The office is in the U.S. [cite:doc-1], and the lab is in Canada.",
    "The office is in the U.S. [cite:doc-1], according to the filing.",
    "The office is in the U.S. [cite:doc-1]; the lab is in Canada.",
    "The office is in the U.S. [cite:doc-1]: the lab is in Canada.",
    "The office is in the U.S. [cite:doc-1] — the lab is in Canada.",
    "The store is on Main St. [cite:doc-1], next to the bank.",
    "The office (in the U.S. [cite:doc-1]) is closed.",
    'The filing says "made in the U.S. [cite:doc-1]" on page two.',
    "Use a cache, e.g. [cite:doc-1], to cut latency.",
    "Compare X vs. [cite:doc-1], as the filing does.",
]

GATED = [
    "The outage started at 5 p.m. [cite:doc-1], when the cache failed.",
    "The outage started at 5 p.m. [cite:doc-1]; the cache had failed.",
    "The vendor is Acme Inc. [cite:doc-1], according to the filing.",
]

STILL_REFUSED = [
    # #455's own inputs.
    "The answer is no. [cite:doc-1] 3 replicas were lost.",
    "The office is in the U.S. [cite:doc-1] The cause is unknown.",
    # A capital or digit behind the punctuation.
    "The answer is no. [cite:doc-1] (3 replicas were lost.)",
    "The office is in the U.S. [cite:doc-1], The cause is unknown.",
    'The office is in the U.S. [cite:doc-1] "The cause is unknown."',
    "The office is in the U.S. [cite:doc-1]; 3 replicas were lost.",
    "The outage started at 5 p.m. [cite:doc-1], The cache failed.",
    # A terminator between the marker and the lowercase word ends the sentence.
    "The office is in the U.S. [cite:doc-1]. and the lab is in Canada.",
    "The office is in the U.S. [cite:doc-1]! the lab is in Canada.",
]

CONTROLS = [
    # Held before and after: no abbreviation, or no punctuation.
    "The office is in Texas [cite:doc-1], and the lab is in Canada.",
    "The office is in the U.S. [cite:doc-1] and the lab is in Canada.",
    "The outage started at 5 p.m. [cite:doc-1] when the cache failed.",
    "The office is in the U.S. [cite:doc-1].",
    "The office is in the U.S. [cite:doc-1], and the lab is in Canada [cite:doc-1].",
]


@pytest.mark.parametrize("text", RESTORED, ids=[t[:60] for t in RESTORED])
def test_punctuated_continuation_after_an_ungated_abbreviations_marker_is_accepted(
    text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _accepted(text, retrieved), split_sentences(text)
    assert len(split_sentences(text)) == 1


@pytest.mark.parametrize("text", GATED, ids=[t[:60] for t in GATED])
def test_punctuated_continuation_after_a_gated_abbreviations_marker_is_accepted(
    text: str, retrieved: list[RetrievalResult]
) -> None:
    assert _accepted(text, retrieved), split_sentences(text)


@pytest.mark.parametrize("text", STILL_REFUSED, ids=[t[:60] for t in STILL_REFUSED])
def test_a_new_sentence_behind_punctuation_still_needs_its_own_marker(
    text: str, retrieved: list[RetrievalResult]
) -> None:
    assert not _accepted(text, retrieved), split_sentences(text)


@pytest.mark.parametrize("text", CONTROLS, ids=[t[:60] for t in CONTROLS])
def test_controls_hold(text: str, retrieved: list[RetrievalResult]) -> None:
    assert _accepted(text, retrieved), split_sentences(text)
