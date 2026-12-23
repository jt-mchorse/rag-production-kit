"""`Compare and contrast X and Y` is the compare pattern with a two-word verb (#465).

`_COMPARE_RE` read only `compare` as the verb, so its lazy first operand began at
"and contrast" and the first sub-query came out as "What is and contrast Redis?".
That sub-query was then searched and fused like any other.
"""

from __future__ import annotations

import pytest

from rag_kit.rewriter import TemplateRewriter

_PAIR = ("What is Redis?", "What is Memcached?")


@pytest.mark.parametrize(
    "query",
    [
        "Compare and contrast Redis and Memcached",
        "Compare and contrast Redis with Memcached.",
        "Compare and contrast Redis to Memcached",
        "Compare and contrast Redis vs Memcached",
        "Compare and contrast Redis vs. Memcached",
        "Compare and   contrast\tRedis versus Memcached?",
        "COMPARE AND CONTRAST Redis AND Memcached",
        "compare & contrast Redis and Memcached",
        "  Compare and contrast Redis and Memcached  ",
    ],
)
def test_and_contrast_is_part_of_the_verb(query: str) -> None:
    out = TemplateRewriter().rewrite(query)
    assert out.reasoning == "compare_pattern"
    assert out.sub_queries == _PAIR


@pytest.mark.parametrize(
    "query",
    [
        "Compare and contrast Redis and Memcached",
        "compare & contrast Redis with Memcached",
        "Compare and contrast and Memcached",
        "Compare & contrast and Memcached",
        "Compare and contrast Redis",
        "Compare and contrast",
    ],
)
def test_no_sub_query_carries_the_verb_remainder(query: str) -> None:
    """Whatever the pattern decides, "contrast" never leaks into an operand.

    The third and fourth rows are the neighbouring wrong fix: an optional
    two-word verb alone lets the engine back off to `compare` when the two-word
    form finds no operands, and "What is and contrast?" comes back.
    """
    out = TemplateRewriter().rewrite(query)
    if out.reasoning == "compare_pattern":
        for sub in out.sub_queries:
            assert "contrast" not in sub.lower(), out.sub_queries
    else:
        assert out.sub_queries == (query,)


@pytest.mark.parametrize(
    "query",
    [
        "Compare and contrast and Memcached",
        "Compare and contrast Redis",
        "Compare and contrast",
    ],
)
def test_two_word_verb_without_two_operands_is_left_undecomposed(query: str) -> None:
    out = TemplateRewriter().rewrite(query)
    assert out.reasoning == "no_decomposition"
    assert out.sub_queries == (query,)


def test_then_split_still_wins_over_a_two_word_compare() -> None:
    """#364's rule holds for the two-word verb too."""
    out = TemplateRewriter().rewrite(
        "Compare and contrast Redis and Memcached. Then explain which is faster."
    )
    assert out.reasoning == "sequential_then_pattern"
    assert len(out.sub_queries) == 2
    assert out.sub_queries[0].startswith("Compare and contrast Redis and Memcached")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Controls: the one-word verb is unchanged, including an operand that
        # merely starts with the word "contrast".
        ("Compare Redis and Memcached", _PAIR),
        ("Compare Redis with Memcached", _PAIR),
        (
            "Compare contrast ratios with brightness",
            ("What is contrast ratios?", "What is brightness?"),
        ),
        (
            "Compare contrasting views with consensus",
            ("What is contrasting views?", "What is consensus?"),
        ),
    ],
)
def test_one_word_verb_is_unchanged(query: str, expected: tuple[str, str]) -> None:
    out = TemplateRewriter().rewrite(query)
    assert out.reasoning == "compare_pattern"
    assert out.sub_queries == expected
