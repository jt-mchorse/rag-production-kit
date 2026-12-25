"""`Acme Inc. E. coli testing ...` is cut at `Inc.` and refused: an accepted limit (#474).

#472 made a lone capital before a lowercase word mid-clause, so `e.g. E. coli`
is one sentence. When the token in front of the genus has a gate of its own
that wants a lowercase continuation (`Inc.`, `a.m.`, `etc.`, `Jr.`, lowercase
`rev.`, a lone capital after an ordinary word), that gate is asked first, sees
the capital `E.`, and cuts. A fully cited sentence is refused.

The fix that reads one fragment further, past the capital to the lowercase
word, was built and measured, and was not made. A sentence may open with an
abbreviated genus: `The vendor of record is Acme Inc. E. coli was found in the
samples [cite:doc-1].` is an uncited claim and then a cited sentence, and it
has the same tokens around the period as the refused row in the title. The
look-ahead accepted all 72 rows of `UNCITED_CLAIMS` x `GENUS_SENTENCES`. They
are refused, and this file keeps them refused: every test in the first section
fails against that look-ahead.

Nothing here changes behaviour. The source change is a comment beside the rule
in `_ends_with_abbreviation`.
"""

from __future__ import annotations

import pytest

from rag_kit.generator import _ABBREVIATIONS, CitationError, enforce_citations, split_sentences
from rag_kit.retriever import RetrievalResult

REFUSE = "refuse"
ACCEPT = "accept"

RETRIEVED = [
    RetrievalResult(external_id="doc-1", text="t", metadata={}, fused_score=0.9, ranks={"dense": 1})
]


def _verdict(text: str) -> str:
    try:
        enforce_citations(text, RETRIEVED)
    except CitationError:
        return REFUSE
    return ACCEPT


# --- the counter-example: a cited sentence that opens with an abbreviated genus

#: An uncited claim ending in each token whose gate reads a lowercase
#: continuation as mid-clause. The last two end in a lone capital.
UNCITED_CLAIMS = [
    "The outage started at 5 a.m.",
    "The outage started at 5 p.m.",
    "The outage started at 5 A.M.",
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
    "The beef was grade A.",
    "The best source is vitamin C.",
]

#: Cited sentences that begin with a capital: the initial of the genus.
GENUS_SENTENCES = [
    "E. coli was found in the samples [cite:doc-1].",
    "S. aureus was resistant in 2020 [cite:doc-1].",
    "C. elegans was sequenced in 1998 [cite:doc-1].",
    "A. thaliana seedlings were used [cite:doc-1].",
]


def test_the_counter_example_table_has_72_rows() -> None:
    assert len(set(UNCITED_CLAIMS)) == 18
    assert len(set(GENUS_SENTENCES)) == 4
    assert all("[cite:" not in claim for claim in UNCITED_CLAIMS)
    assert all(sentence[0].isupper() and sentence[1] == "." for sentence in GENUS_SENTENCES)


@pytest.mark.parametrize("sentence", GENUS_SENTENCES)
@pytest.mark.parametrize("claim", UNCITED_CLAIMS)
def test_an_uncited_claim_does_not_ride_a_sentence_that_opens_with_a_genus(
    claim: str, sentence: str
) -> None:
    """The row a look-ahead past the capital accepts. It must stay refused."""
    text = f"{claim} {sentence}"
    assert split_sentences(text) == [claim, sentence]
    assert _verdict(text) == REFUSE


@pytest.mark.parametrize("sentence", GENUS_SENTENCES)
@pytest.mark.parametrize("claim", UNCITED_CLAIMS)
def test_control_the_same_two_sentences_pass_when_both_are_cited(claim: str, sentence: str) -> None:
    """The refusal above is for the missing marker, not for the genus sentence."""
    text = f"{claim} [cite:doc-1] {sentence}"
    assert split_sentences(text) == [f"{claim} [cite:doc-1]", sentence]
    assert _verdict(text) == ACCEPT
    assert _verdict(sentence) == ACCEPT


# --- the cost: the mid-clause form with the same tokens is refused too --------

#: One cited sentence each. Refused, because the tokens around the first
#: period are those of a row above. The first is the row in the issue.
REFUSED_MID_CLAUSE = [
    ("The supplier, Acme Inc.", "E. coli testing was negative [cite:doc-1]."),
    ("Sampling began at 5 a.m.", "E. coli counts rose by noon [cite:doc-1]."),
    ("We tested for Salmonella, Listeria, etc.", "E. coli counts were not taken [cite:doc-1]."),
    ("The method of Vaswani et al.", "E. coli genomes were not used [cite:doc-1]."),
    ("The beef was grade A.", "E. coli testing was negative [cite:doc-1]."),
]


@pytest.mark.parametrize(("head", "tail"), REFUSED_MID_CLAUSE)
def test_accepted_limit_the_mid_clause_form_is_cut_at_the_abbreviation(
    head: str, tail: str
) -> None:
    text = f"{head} {tail}"
    assert split_sentences(text) == [head, tail]
    assert _verdict(text) == REFUSE


def test_the_refused_row_and_the_counter_example_differ_only_after_the_genus() -> None:
    """Why no token rule separates them: the text up to `coli` has the same shape."""
    refused = "The supplier, Acme Inc. E. coli testing was negative [cite:doc-1]."
    counter = "The vendor of record is Acme Inc. E. coli was found in the samples [cite:doc-1]."
    assert refused.split("Acme")[1][:14] == counter.split("Acme")[1][:14] == " Inc. E. coli "
    assert _verdict(refused) == _verdict(counter) == REFUSE


WRITTEN_WITHOUT_THE_CUT = [
    "The supplier, Acme Inc., reported that E. coli testing was negative [cite:doc-1].",
    "E. coli testing by the supplier, Acme Inc., was negative [cite:doc-1].",
    "Sampling began at 5 a.m. and E. coli counts rose by noon [cite:doc-1].",
]


@pytest.mark.parametrize("text", WRITTEN_WITHOUT_THE_CUT)
def test_control_the_genus_is_accepted_when_it_does_not_follow_the_abbreviation(text: str) -> None:
    assert split_sentences(text) == [text]
    assert _verdict(text) == ACCEPT


# --- the measurement: every spelling, three continuations ----------------------

#: `The result was <front> <tail>`, measured on `main` 613db6b. The columns of
#: the issue's first acceptance item, plus the bare lowercase word.
GENUS = "E. coli in every sample [cite:doc-1]."
CAPITAL_THEN_SENTENCE = "E. The sky is blue [cite:doc-1]."
SENTENCE = "The sky is blue [cite:doc-1]."
LOWERCASE_WORD = "coli in every sample [cite:doc-1]."

#: A title in title case: one sentence whatever follows, the capital is an initial.
TITLES = frozenset(
    {"Dr.", "Gen.", "Mr.", "Mrs.", "Ms.", "Prof.", "Rep.", "Rev.", "Sen.", "Sr.", "St."}
)  # fmt: skip

#: Ungated: the abbreviation merges with anything, and #472 reads the capital.
UNGATED = frozenset(
    {
        "cf.", "Cf.", "CF.", "e.g.", "E.g.", "E.G.", "i.e.", "I.e.", "I.E.",
        "viz.", "Viz.", "VIZ.", "vs.", "Vs.", "VS.",
        "e.u.", "E.u.", "E.U.", "u.k.", "U.k.", "U.K.", "u.n.", "U.n.", "U.N.",
        "u.s.", "U.s.", "U.S.", "st.", "ST.",
        "DR.", "GEN.", "MR.", "MRS.", "MS.", "PROF.", "REP.", "REV.", "SEN.", "SR.",
    }
)  # fmt: skip

#: Gated on a lowercase continuation: the accepted limit. Cut before `E. coli`.
LOWERCASE_GATED = frozenset(
    {
        "a.m.", "A.m.", "A.M.", "p.m.", "P.m.", "P.M.",
        "etc.", "Etc.", "ETC.", "al.", "Al.", "AL.",
        "inc.", "Inc.", "INC.", "ltd.", "Ltd.", "LTD.", "llc.", "Llc.", "LLC.",
        "corp.", "Corp.", "CORP.", "co.", "Co.", "CO.",
        "jr.", "Jr.", "JR.", "sr.",
        "dr.", "mr.", "mrs.", "prof.", "rev.", "gen.", "sen.", "rep.",
    }
)  # fmt: skip

#: Gated on a digit, or on the token's own case: cut before any word at all,
#: so the look-ahead would not have moved these.
DIGIT_OR_CASE_GATED = frozenset(
    {
        "no.", "No.", "NO.", "vol.", "Vol.", "VOL.", "fig.", "Fig.", "FIG.",
        "eq.", "Eq.", "EQ.", "pp.", "Pp.", "PP.", "ms.",
    }
)  # fmt: skip

#: front group -> verdicts for (GENUS, CAPITAL_THEN_SENTENCE, SENTENCE, LOWERCASE_WORD)
GROUPS = [
    (TITLES, (ACCEPT, ACCEPT, ACCEPT, ACCEPT)),
    (UNGATED, (ACCEPT, REFUSE, ACCEPT, ACCEPT)),
    (LOWERCASE_GATED, (REFUSE, REFUSE, REFUSE, ACCEPT)),
    (DIGIT_OR_CASE_GATED, (REFUSE, REFUSE, REFUSE, REFUSE)),
]


def _every_spelling() -> set[str]:
    return {
        f"{case}."
        for entry in _ABBREVIATIONS
        for case in (entry, entry.capitalize(), entry.upper())
    }


def test_the_four_groups_partition_every_spelling() -> None:
    groups = [group for group, _ in GROUPS]
    assert [len(group) for group in groups] == [11, 39, 39, 16]
    assert sum(len(group) for group in groups) == len(frozenset().union(*groups)) == 105
    assert frozenset().union(*groups) == _every_spelling()


@pytest.mark.parametrize(
    ("front", "want"),
    sorted((front, want) for group, want in GROUPS for front in group),
)
def test_the_measured_table(front: str, want: tuple[str, str, str, str]) -> None:
    got = tuple(
        _verdict(f"The result was {front} {tail}")
        for tail in (GENUS, CAPITAL_THEN_SENTENCE, SENTENCE, LOWERCASE_WORD)
    )
    assert got == want


@pytest.mark.parametrize("front", ["J.", "(J."])
def test_a_lone_capital_after_an_ordinary_word_is_in_the_limit_too(front: str) -> None:
    head = f"The result was {front}"
    assert split_sentences(f"{head} {GENUS}") == [head, GENUS]
    assert _verdict(f"{head} {GENUS}") == REFUSE
    assert _verdict(f"{head} {LOWERCASE_WORD}") == ACCEPT


def test_control_an_ordinary_word_is_not_in_the_limit() -> None:
    assert _verdict(f"The result was by {GENUS}") == ACCEPT
    assert _verdict(f"The result was citrus. {GENUS}") == REFUSE
