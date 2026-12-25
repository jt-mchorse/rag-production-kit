"""A cited sentence naming `E. coli` was cut after the capital and refused (#472).

A lone capital with a period ends a sentence ("vitamin C.", #126) unless it is
a name's initial after a title ("Dr. J. Smith", #470). Neither rule looked at
what follows, so the abbreviated genus of a species name was cut from its own
sentence: `split_sentences` gave `['The outbreak was caused by E.', 'coli in
2020 [cite:doc-1].']` and a fully cited answer was refused. #471 narrowed the
name context to titles, which added the same refusal behind `e.g.`, `vs.`,
`i.e.`, `cf.` and `U.S.`.

Measured through `enforce_citations`: rows 1 to 5 of `ISSUE_ROWS` were accepted
on the parent of #471 (f27b49c) and refused on `main` 57e53c5; row 6 was
refused on both.

The rule now also reads the continuation: a lowercase letter after the capital
is mid-clause, the discriminator the `a.m.` / `etc.` / `et al.` / `Inc.` /
`Jr.` / lowercase `rev.` gates already use. `ACCEPT` means the text is one
cited claim; `REFUSE` means an uncited claim ends at the capital.
"""

from __future__ import annotations

import pytest

from rag_kit import generator
from rag_kit.generator import (
    _ABBREVIATIONS,
    CitationError,
    _ends_with_abbreviation,
    enforce_citations,
    split_sentences,
)
from rag_kit.retriever import RetrievalResult

REFUSE = "refuse"
ACCEPT = "accept"

#: The sentence an uncited claim would ride on. It starts with a capital.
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


# --- the issue's six rows -----------------------------------------------------

ISSUE_ROWS = [
    "Some bacteria, e.g. E. coli, were found in the samples [cite:doc-1].",
    "Resistance was higher in Klebsiella vs. E. coli isolates [cite:doc-1].",
    "The second pathogen, i.e. S. aureus, was resistant [cite:doc-1].",
    "The model organism (cf. C. elegans) was sequenced in 1998 [cite:doc-1].",
    "Rates were higher in the U.S. E. coli outbreak of 2020 [cite:doc-1].",
    "The outbreak was caused by E. coli in 2020 [cite:doc-1].",  # refused before #471 too
]


@pytest.mark.parametrize("text", ISSUE_ROWS)
def test_a_cited_sentence_with_an_abbreviated_genus_is_one_sentence(text: str) -> None:
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


MORE_SPECIES_ROWS = [
    "E. coli was found in the samples [cite:doc-1].",  # the capital opens the text
    "The culture (E. coli) grew overnight [cite:doc-1].",
    'The label read "B. subtilis" on both plates [cite:doc-1].',
    "The assay used *C. elegans* larvae [cite:doc-1].",
    "Both E. coli and S. aureus were resistant [cite:doc-1].",
    "The host was A. thaliana, viz. C. rubella was not used [cite:doc-1].",
    "The plates held E. coli. The count was 40 [cite:doc-1].",  # two sentences, see below
]


@pytest.mark.parametrize("text", MORE_SPECIES_ROWS[:-1])
def test_the_genus_may_open_the_text_or_sit_behind_an_opener(text: str) -> None:
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


def test_the_species_sentence_still_ends_at_its_own_period() -> None:
    """Merging `E.` with `coli.` does not carry on into the next sentence."""
    text = MORE_SPECIES_ROWS[-1]
    assert split_sentences(text) == ["The plates held E. coli.", "The count was 40 [cite:doc-1]."]
    assert _verdict(text) == REFUSE


# --- every #126 / #470 row stays refused --------------------------------------

STILL_REFUSED_CLAIMS = [
    "The best source is vitamin C.",  # #126
    "The patient has hepatitis B.",
    "The beef was grade A.",
    "The donor was type O.",
    "We compared vitamin A vs. C.",  # #470
    "Pick the first option, i.e. A.",
    "Use a drive letter, e.g. C.",
    "See the other grade, cf. B.",
    "There is one option left, viz. B.",
    "We compared vitamin A vs C.",
    "They are Gen Z.",
    "The board is Rev C.",
    "The outbreak was caused by E.",
]

#: What may follow an uncited claim and must NOT pull it into the next sentence.
BOUNDARY_FOLLOW_ONS = [
    CITED_NEXT,
    "Coli was the strain found [cite:doc-1].",
    "3 replicas were lost [cite:doc-1].",
    "(The filing was made in 2020) [cite:doc-1].",
    "(the filing was made in 2020) [cite:doc-1].",
    '"the filing was made in 2020" [cite:doc-1].',
    "Écoles were closed in 2020 [cite:doc-1].",
]


@pytest.mark.parametrize("follow_on", BOUNDARY_FOLLOW_ONS)
@pytest.mark.parametrize("claim", STILL_REFUSED_CLAIMS)
def test_control_an_uncited_claim_before_a_capitalised_sentence_is_refused(
    claim: str, follow_on: str
) -> None:
    text = f"{claim} {follow_on}"
    assert split_sentences(text) == [claim, follow_on]
    assert _verdict(text) == REFUSE


@pytest.mark.parametrize("claim", STILL_REFUSED_CLAIMS)
def test_control_a_claim_that_ends_the_text_is_refused(claim: str) -> None:
    assert _verdict(claim) == REFUSE


@pytest.mark.parametrize("claim", STILL_REFUSED_CLAIMS)
def test_control_a_merged_sentence_still_needs_a_marker(claim: str) -> None:
    """The lowercase continuation makes one sentence; it does not make it cited."""
    text = f"{claim} and the rest was not measured."
    assert _verdict(text) == REFUSE


# --- every abbreviation, every spelling, in front of the capital --------------


def _spellings(entry: str) -> list[str]:
    """Lowercase, title case and capitals, each with and without the period."""
    cases = dict.fromkeys((entry, entry.capitalize(), entry.upper()))
    return [f"{case}{dot}" for case in cases for dot in (".", "")]


FRONT_TOKENS = [
    *(form for entry in sorted(_ABBREVIATIONS) for form in _spellings(entry)),
    "by", "vitamin", "grade", "of", "bacteria,", "2020", "eBay", "(by", "(cf.", "J.", "(J.",
]  # fmt: skip


def test_the_table_walks_every_abbreviation() -> None:
    assert len(FRONT_TOKENS) == len(_ABBREVIATIONS) * 6 + 11
    assert len(set(FRONT_TOKENS)) == len(FRONT_TOKENS)


#: A RECORD OF CURRENT BEHAVIOUR, not a requirement. The tokens whose OWN
#: period is cut in front of a capital, before the lone capital is ever asked
#: about: the gated abbreviations (a lowercase or digit continuation only), the
#: lowercase titles and unit, and an initial after an ordinary word. So `...
#: Acme Inc. E. coli ...` and `... at 5 a.m. E. coli ...` are refused. Written
#: out, not computed. #472 does not change these rows: they were refused on
#: `main` and on the parent of #471 as well. A later fix to one of those gates
#: may accept some of them, and should then take its tokens out of this set.
#:
#: #474 looked for that fix and did not make it. Reading past the capital to
#: the lowercase word accepts these rows, and with them an uncited claim in
#: front of a cited sentence that opens with `E. coli`. The reason is beside
#: the rule in `generator.py`, and the rows that decided it are in
#: `tests/test_citation_gated_abbreviation_before_a_genus.py`. So for the
#: lowercase-continuation gates and the lone capital this is an accepted
#: limit; the rows stay refused.
CUT_BY_THEIR_OWN_GATE = frozenset(
    {
        "a.m.", "A.m.", "A.M.", "p.m.", "P.m.", "P.M.",
        "etc.", "Etc.", "ETC.", "al.", "Al.", "AL.",
        "inc.", "Inc.", "INC.", "ltd.", "Ltd.", "LTD.", "llc.", "Llc.", "LLC.",
        "corp.", "Corp.", "CORP.", "co.", "Co.", "CO.",
        "no.", "No.", "NO.", "vol.", "Vol.", "VOL.", "fig.", "Fig.", "FIG.",
        "eq.", "Eq.", "EQ.", "pp.", "Pp.", "PP.",
        "jr.", "Jr.", "JR.", "sr.",
        "dr.", "mr.", "mrs.", "ms.", "prof.", "rev.", "gen.", "sen.", "rep.",
        "J.", "(J.",
    }
)  # fmt: skip


def test_the_own_gate_set_is_inside_the_table() -> None:
    assert set(FRONT_TOKENS) > CUT_BY_THEIR_OWN_GATE
    assert len(CUT_BY_THEIR_OWN_GATE) == 57


@pytest.mark.parametrize("front", FRONT_TOKENS)
def test_a_lowercase_continuation_keeps_the_capital_in_its_sentence(front: str) -> None:
    """`E.` is never cut from `coli`, whatever token stands in front of it."""
    head = f"The result was {front}"
    tail = "E. coli in every sample [cite:doc-1]."
    text = f"{head} {tail}"
    if front in CUT_BY_THEIR_OWN_GATE:
        # Recorded, not required: the cut is the front token's, at ITS period
        # (`Acme Inc. E. coli ...`). What #472 requires is the second half of
        # the split: `E.` stays with `coli`.
        assert split_sentences(text) == [head, tail]
        assert _verdict(text) == REFUSE
    else:
        assert split_sentences(text) == [text]
        assert _verdict(text) == ACCEPT


#: The table without the two lone capitals: `was J. C. The ...` is cut at `J.`.
FRONT_TOKENS_BEFORE_A_CAPITAL = [front for front in FRONT_TOKENS if front not in {"J.", "(J."}]


@pytest.mark.parametrize("front", FRONT_TOKENS_BEFORE_A_CAPITAL)
def test_a_capitalised_continuation_is_decided_by_the_name_context_alone(front: str) -> None:
    """Before a capital the new rule adds nothing: only `_is_name_context` merges.

    The name contexts are the gap #471 recorded (`Dr. C. The ...`); every other
    token in front leaves the uncited claim refused.
    """
    claim = f"The result was {front} C."
    want = ACCEPT if generator._is_name_context(front) else REFUSE
    assert _verdict(f"{claim} {CITED_NEXT}") == want
    assert _ends_with_abbreviation(claim, CITED_NEXT) is (want == ACCEPT)


def test_the_capitalised_table_is_not_all_one_verdict() -> None:
    contexts = [f for f in FRONT_TOKENS_BEFORE_A_CAPITAL if generator._is_name_context(f)]
    assert {"Dr.", "St"} <= set(contexts)
    assert not {"vs.", "by"} & set(contexts)
    assert len(contexts) == 20  # the spellings #471 lists as NAME_CONTEXT_FORMS


def test_an_initial_after_an_initial_before_a_capital_is_unchanged() -> None:
    assert _verdict("It was filed by Dr. J. K. Smith in 2020 [cite:doc-1].") == ACCEPT
    assert _verdict(f"The result was J. C. {CITED_NEXT}") == REFUSE


# --- the rule itself -----------------------------------------------------------

FOLLOWING = [
    ("coli in 2020 [cite:doc-1].", True),
    ("  coli in 2020 [cite:doc-1].", True),
    ("écoles were closed [cite:doc-1].", True),
    ("iPhone sales rose [cite:doc-1].", True),  # the accepted risk, below
    ("Coli in 2020 [cite:doc-1].", False),
    ("", False),
    ("   ", False),
    ("3 replicas [cite:doc-1].", False),
    ("(coli) in 2020 [cite:doc-1].", False),
    ('"coli" in 2020 [cite:doc-1].', False),
    ("[cite:doc-1].", False),
    ("- coli", False),
]


@pytest.mark.parametrize(("following", "want"), FOLLOWING, ids=[ascii(f) for f, _ in FOLLOWING])
def test_the_lone_capital_gate_reads_the_first_character_that_follows(
    following: str, want: bool
) -> None:
    assert _ends_with_abbreviation("The outbreak was caused by E.", following) is want


@pytest.mark.parametrize("last", ["e.", "EC.", "E!", "E?", "3.", "É.", "E"])
def test_only_a_lone_capital_with_a_period_is_read_this_way(last: str) -> None:
    """A lowercase letter, two capitals, a digit or another terminator is not the rule's token.

    `É.` is a lone capital and is: listed to show the test is by `str.isupper`.
    """
    want = last in {"É.", "E"}  # `E` with no dot is the same core; the splitter never asks
    assert _ends_with_abbreviation(f"The outbreak was caused by {last}", "coli in 2020") is want


# --- the accepted risk, and what the older gates do with the same input --------

#: Words that open a sentence with a lowercase letter.
LOWERCASE_LED_OPENERS = ["iPhone", "mRNA", "pH", "eBay"]

#: A claim ending in each entry that an existing gate reads by its lowercase
#: continuation, as the comments beside those gates list them.
OLDER_GATE_CLAIMS = [
    "The outage started at 5 a.m.",
    "The outage started at 5 p.m.",
    "We support JSON, CSV, etc.",
    "The method was introduced by Vaswani et al.",
    "The vendor of record is Acme Inc.",
    "The vendor of record is Acme Ltd.",
    "The vendor of record is Acme LLC.",
    "The vendor of record is Acme Corp.",
    "The vendor of record is Acme Co.",
    "The company was founded by John Smith Jr.",
    "The company was founded by Henry Ford Sr.",
    "This is the latest rev.",
    "Ask your sales rep.",
    "The console is next gen.",
    "Ask the prof.",
]

LONE_CAPITAL_CLAIMS = ["The best source is vitamin C.", "We compared vitamin A vs. C."]


@pytest.mark.parametrize("opener", LOWERCASE_LED_OPENERS)
@pytest.mark.parametrize("claim", LONE_CAPITAL_CLAIMS)
def test_accepted_risk_a_next_sentence_opening_in_lowercase_merges(claim: str, opener: str) -> None:
    """`vitamin C. iPhone sales rose [cite:x].` is read as one cited sentence.

    The cost of reading `E. coli` correctly. The comment beside the rule in
    `_ends_with_abbreviation` states it; this pins it so a change shows up.
    """
    text = f"{claim} {opener} figures were published in 2020 [cite:doc-1]."
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


@pytest.mark.parametrize("opener", LOWERCASE_LED_OPENERS)
@pytest.mark.parametrize("claim", OLDER_GATE_CLAIMS)
def test_control_the_older_lowercase_gates_merge_the_same_input(claim: str, opener: str) -> None:
    """The comment says the older gates already had this exposure. They do."""
    text = f"{claim} {opener} figures were published in 2020 [cite:doc-1]."
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


@pytest.mark.parametrize("claim", OLDER_GATE_CLAIMS + LONE_CAPITAL_CLAIMS)
def test_control_every_one_of_those_claims_is_refused_before_a_capital(claim: str) -> None:
    assert _verdict(f"{claim} {CITED_NEXT}") == REFUSE


@pytest.mark.parametrize("opener", LOWERCASE_LED_OPENERS)
def test_control_a_claim_ending_in_an_ordinary_word_never_merges(opener: str) -> None:
    text = f"The best source is citrus. {opener} figures were published in 2020 [cite:doc-1]."
    assert _verdict(text) == REFUSE


# --- a marker straight after the capital ---------------------------------------


@pytest.mark.parametrize("claim", ["The beef was grade A.", "The outage started at 5 p.m."])
def test_a_marker_after_the_period_is_read_as_the_other_gates_read_it(claim: str) -> None:
    """#453's rule for a marker behind an abbreviation's period, now the same for a capital.

    The `p.m.` row is the control: it behaved this way before.
    """
    assert _verdict(f"{claim} [cite:doc-1] and the rest of it was fine.") == ACCEPT
    assert _verdict(f"{claim} [cite:doc-1] The rest of it was fine.") == REFUSE
    assert _verdict(f"{claim} [cite:doc-1]") == ACCEPT


def test_control_471s_accepted_cost_is_unchanged() -> None:
    """An initial before a capitalised surname is still cut: the continuation is a capital."""
    assert _verdict("See e.g. J. Smith's paper [cite:doc-1].") == REFUSE
    assert _verdict("Roe vs. J. Doe was decided in 2020 [cite:doc-1].") == REFUSE
