"""A rewriter never keeps a punctuation-only step beside a real sub-query (#447).

`_split_then` and `AnthropicRewriter` filtered steps with `is_blank`, which is a
character test: whitespace or a format character. `is_blank`'s docstring says
what that stands for, text that yields no `word_tokens` token. A lone `?` has
no token either, but it is not a blank character, so it was kept. Measured on
`8958cb4`:

    'Install the CLI. Then?'     ('Install the CLI.', '?')
    'Install the CLI. Then.'     ('Install the CLI.', '.')
    'A. Then B. Then ?'          ('A.', 'B.', '?')
    AnthropicRewriter, model returns ["Install the CLI", "?"]
                                 ('Install the CLI', '?')

`Retriever.search` runs one hybrid search per sub-query and fuses them, so the
`?` was embedded and searched like the real step. A step with no token is now
dropped, and the Then-split declines when fewer than two steps remain.

The "X and Y" split needs no change: every conjunct must begin with a question
word, which is a token. `is_blank` and what `RewriteResult` refuses are
unchanged.
"""

from __future__ import annotations

import pytest

from rag_kit import AnthropicRewriter, RewriteResult, TemplateRewriter
from rag_kit.text import is_blank, word_tokens
from tests.test_rewriter import _fake_client_for

# Steps with no `word_tokens` token that `is_blank` does not call blank.
_TOKENLESS = ["?", ".", "!", "?!", '"?"', "(?)", "**", "？", "。", "¿?", "🙂", "-"]

# query -> (reasoning, sub_queries) once the token-less step is dropped.
_THEN_ROWS: dict[str, tuple[str, tuple[str, ...]]] = {
    # The three rows of the issue.
    "Install the CLI. Then?": ("no_decomposition", ("Install the CLI. Then?",)),
    "Install the CLI. Then.": ("no_decomposition", ("Install the CLI. Then.",)),
    "A. Then B. Then ?": ("sequential_then_pattern", ("A.", "B.")),
    # The same step after a punctuated connective, and in other positions.
    "Install the CLI. Then, ?": ("no_decomposition", ("Install the CLI. Then, ?",)),
    'Install the CLI. Then "?"': ("no_decomposition", ('Install the CLI. Then "?"',)),
    "Install it。 Then ？": ("no_decomposition", ("Install it。 Then ？",)),
    "?. Then install the CLI.": ("no_decomposition", ("?. Then install the CLI.",)),
    "?! Then run it. Then test it.": ("sequential_then_pattern", ("run it.", "test it.")),
    "Run it. Then ? Then test it.": ("sequential_then_pattern", ("Run it.", "test it.")),
}

# Rows `8958cb4` already answered this way; they must not move.
_THEN_CONTROLS: dict[str, tuple[str, tuple[str, ...]]] = {
    # A step with a token stays, however short.
    "Install the CLI. Then what?": ("sequential_then_pattern", ("Install the CLI.", "what?")),
    "Install the CLI. Then 2?": ("sequential_then_pattern", ("Install the CLI.", "2?")),
    "Install the CLI. Then 何?": ("sequential_then_pattern", ("Install the CLI.", "何?")),
    # A blank step was already dropped.
    "Install the CLI. Then   ": ("no_decomposition", ("Install the CLI. Then",)),
    "Install the CLI. Then ​": ("no_decomposition", ("Install the CLI. Then",)),
    # An ellipsis after the connective is part of the connective (#332).
    "Install the CLI. Then ...": ("no_decomposition", ("Install the CLI. Then ...",)),
    # An ordinary two-step query, and punctuation inside a step.
    "Install the CLI. Then run the tests.": (
        "sequential_then_pattern",
        ("Install the CLI.", "run the tests."),
    ),
    'Read "Dune?". Then (optionally) review it.': (
        "sequential_then_pattern",
        ('Read "Dune?".', "(optionally) review it."),
    ),
    # A query that is only punctuation is not a Then-split and is returned whole.
    "?": ("no_decomposition", ("?",)),
}


@pytest.mark.parametrize("query", list(_THEN_ROWS))
def test_then_split_drops_a_step_with_no_token(query: str) -> None:
    result = TemplateRewriter().rewrite(query)
    assert (result.reasoning, result.sub_queries) == _THEN_ROWS[query]


@pytest.mark.parametrize("query", list(_THEN_CONTROLS))
def test_then_split_controls_are_unchanged(query: str) -> None:
    result = TemplateRewriter().rewrite(query)
    assert (result.reasoning, result.sub_queries) == _THEN_CONTROLS[query]


@pytest.mark.parametrize("step", _TOKENLESS)
@pytest.mark.parametrize(
    "template",
    ["Install the CLI. Then {S}", "Install the CLI. Then run it. Then {S}", "{S}. Then run it."],
)
def test_no_decomposition_holds_a_token_less_sub_query(template: str, step: str) -> None:
    # The table's premise: the step is not blank, and has nothing to search for.
    assert not is_blank(step)
    assert not word_tokens(step)
    result = TemplateRewriter().rewrite(template.replace("{S}", step))
    if len(result.sub_queries) > 1:
        assert [sq for sq in result.sub_queries if not word_tokens(sq)] == []
    else:
        assert result.reasoning == "no_decomposition"


@pytest.mark.parametrize(
    "query",
    [
        "Who is X and what?",
        "What and who?",
        "Who? and what?",
        "Who is X and ?",
        "? and ?",
        "Where is Anthropic headquartered and who founded it?",
    ],
)
def test_and_split_never_had_the_gap(query: str) -> None:
    # Control: each conjunct must start with a question word, so it has a token.
    result = TemplateRewriter().rewrite(query)
    if result.reasoning == "multi_question_and_pattern":
        assert all(word_tokens(sq) for sq in result.sub_queries)
    else:
        assert result.sub_queries == (query,)


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        (["Install the CLI", "?"], ("Install the CLI",)),
        (["?", "Install the CLI", "...", "run the tests"], ("Install the CLI", "run the tests")),
        (["Install the CLI", '"?"', "？"], ("Install the CLI",)),
    ],
)
def test_anthropic_rewriter_drops_a_token_less_entry(
    returned: list[str], expected: tuple[str, ...]
) -> None:
    rw = AnthropicRewriter(client=_fake_client_for({"sub_queries": returned, "reasoning": "r"}))
    assert rw.rewrite("q").sub_queries == expected


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        # Nothing to drop.
        (["Install the CLI", "what?"], ("Install the CLI", "what?")),
        # A blank entry was already dropped (#424).
        (["Install the CLI", "​"], ("Install the CLI",)),
        # No entry has a token: the list is kept, as before, not refused.
        (["?"], ("?",)),
        (["...", "!"], ("...", "!")),
    ],
)
def test_anthropic_rewriter_controls_are_unchanged(
    returned: list[str], expected: tuple[str, ...]
) -> None:
    rw = AnthropicRewriter(client=_fake_client_for({"sub_queries": returned, "reasoning": "r"}))
    assert rw.rewrite("q").sub_queries == expected


def test_is_blank_and_rewrite_result_are_unchanged() -> None:
    # Control: the fix is in the two filters, not in the shared definition.
    assert not is_blank("?")
    assert RewriteResult(sub_queries=("a", "?"), reasoning="r").sub_queries == ("a", "?")
