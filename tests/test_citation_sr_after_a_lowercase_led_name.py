"""An uncited claim ending in ``al-Rashid Sr.`` does not ride the next citation (#461).

The ``Sr.`` gate separates the name suffix ("Henry Ford Sr.") from the title
("signed by Sr. Maria") by what precedes it: the suffix follows a capitalized
name word. It tested the previous token's first *character*, so a name word
that starts lowercase (``al-Rashid``, ``d'Arcy``, ``el-Sayed``) or has
something attached in front (``chairman—Ford``, ``~~Ford``) kept the title
reading, the period was not a boundary, and the uncited claim was accepted on
the next sentence's ``[cite:...]``. The same claims with ``Jr.`` were refused.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag_kit.generator import AnthropicGenerator, GeneratedAnswer, Refusal
from rag_kit.retriever import RetrievalResult

RESULTS = [RetrievalResult("doc-1", "Use a cache such as Redis for hot keys.", {}, 0.5, {})]
NEXT = " The next claim is cited [cite:doc-1]."


class _Client:
    def __init__(self, text: str) -> None:
        self.messages = SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                content=[SimpleNamespace(text=text)], stop_reason="end_turn"
            )
        )


def _generate(text: str) -> GeneratedAnswer | Refusal:
    return AnthropicGenerator(client=_Client(text)).generate("q?", RESULTS, threshold=0.02)


def _refused_at(text: str) -> str | None:
    out = _generate(text)
    if isinstance(out, GeneratedAnswer):
        return None
    assert out.reason == "unparseable_output"
    return out.detail


UNCITED_NAME_CLAIMS = [
    "The firm was founded by Ahmed al-Rashid Sr.",
    "The estate went to Henri d'Arcy Sr.",
    "The firm was founded by Omar el-Sayed Sr.",
    "It was led by the chairman—Ford Sr.",
    "It was led by the chairman/Ford Sr.",
    "The chairman is ~~Ford Sr.",
    "The chairman is `Ford Sr.",
    "The chairman is »Ford Sr.",
    "The chairman is ¿Ford Sr.",
    "The chairman is $Ford Sr.",
]


@pytest.mark.parametrize("claim", UNCITED_NAME_CLAIMS)
def test_an_uncited_claim_ending_in_a_name_and_sr_is_refused(claim: str) -> None:
    detail = _refused_at(claim + NEXT)
    assert detail is not None, f"accepted: {claim + NEXT!r}"
    assert "no [cite:...] marker" in detail
    assert repr(claim) in detail


@pytest.mark.parametrize("claim", UNCITED_NAME_CLAIMS)
def test_the_same_claim_with_jr_was_and_is_refused(claim: str) -> None:
    """Control: green before the fix. `Jr.` has no title sense and no gate."""
    assert _refused_at(claim[: -len("Sr.")] + "Jr." + NEXT) is not None


@pytest.mark.parametrize(
    "claim",
    [
        "The firm was founded by Henry Ford Sr.",
        "The firm was founded by Ahmed Al-Rashid Sr.",
        "The firm was founded by Tim McDonald-o'Neil Sr.",
    ],
)
def test_a_capital_led_name_was_and_is_refused(claim: str) -> None:
    """Control: green before the fix."""
    assert _refused_at(claim + NEXT) is not None


@pytest.mark.parametrize("opener", ["(", "[", '"', "'", "**", "_", "“", "«"])
@pytest.mark.parametrize("name", ["al-Rashid", "d'Arcy", "Ford"])
def test_an_opener_in_front_of_the_name_changes_nothing(opener: str, name: str) -> None:
    """#459's reader strips these; the wrapped name is refused as the bare one is."""
    assert _refused_at(f"The firm was founded by {opener}{name} Sr.{NEXT}") is not None


@pytest.mark.parametrize(
    "text",
    [
        # The title sense: no capital anywhere in the word before `Sr.`.
        "The letter was signed by Sr. Maria Lopez [cite:doc-1].",
        "Sr. Maria Lopez signed the letter [cite:doc-1].",
        "The letter was signed by (Sr. Maria Lopez) [cite:doc-1].",
        # A lowercase continuation is mid-clause whatever precedes `Sr.`.
        "Ahmed al-Rashid Sr. founded the firm [cite:doc-1].",
        "Henri d'Arcy Sr. founded the firm [cite:doc-1].",
        # Cited on its own, the claim is fine.
        "The firm was founded by Ahmed al-Rashid Sr. [cite:doc-1]",
    ],
)
def test_title_sense_and_cited_forms_stay_accepted(text: str) -> None:
    """Controls: green before the fix."""
    assert isinstance(_generate(text), GeneratedAnswer), _refused_at(text)


def test_a_wholly_lowercase_name_keeps_the_title_reading() -> None:
    """Recorded, not endorsed: `bell hooks Sr.` reads like `signed by Sr.` (#461 scope)."""
    assert _refused_at("The essay is by bell hooks Sr." + NEXT) is None


@pytest.mark.parametrize("prev", ["by", "the", "from", "and", "senior", "(by", "—by", "2019"])
def test_a_word_with_no_capital_before_sr_keeps_the_title_reading(prev: str) -> None:
    """Control: green before the fix. The widened rule still needs a capital somewhere."""
    assert _refused_at(f"It was signed {prev} Sr. Maria Lopez [cite:doc-1].") is None


@pytest.mark.parametrize("prev", ["etc.", "p.m.", "al.", "U.S.", "Inc.", "Dr."])
@pytest.mark.parametrize("suffix", ["Sr.", "Jr.", "sr.", "jr."])
def test_an_abbreviation_before_the_suffix_is_read_as_before(prev: str, suffix: str) -> None:
    """Control: green before the fix. None of these has a capital after a lowercase start."""
    assert _refused_at(f"It was signed by {prev} {suffix}{NEXT}") is not None


@pytest.mark.parametrize("prev", ["eBay", "iPhone", "macOS"])
def test_an_inner_capital_word_that_is_no_name_reads_as_a_capital_led_one(prev: str) -> None:
    """`eBay Sr.` now reads as `Ford Sr.` does, in both shapes."""
    for follow in (NEXT, " Maria Lopez [cite:doc-1]."):
        assert _refused_at(f"It was signed by Ford Sr.{follow}") is not None
        assert _refused_at(f"It was signed by {prev} Sr.{follow}") is not None
