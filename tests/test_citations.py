from types import SimpleNamespace

from agents.citations import (
    citation_coverage,
    extract_cited_ids,
    find_uncited_sentences,
    split_sentences,
    strip_citations,
)


def test_extracts_all_citation_styles():
    assert extract_cited_ids("a [S1,S2] b [S3][S4]. c [S1, S9]") == ["S1", "S2", "S3", "S4", "S9"]


def test_strip_citations_fixes_spacing():
    assert strip_citations("Loops verify output [S1][S2].") == "Loops verify output."


def test_split_sentences_skips_headers_tables_and_markup():
    text = (
        "## A header that is long enough to flag\n"
        "| col a | col b |\n"
        "- **Bold claim here.** Next one [S1]."
    )
    assert split_sentences(text) == ["Bold claim here.", "Next one [S1]."]


def test_flags_uncited_example_only():
    draft = (
        "LLMs bluff because benchmarks reward guessing [S3]. "
        "A model once cited a vaccine study that does not exist, with unwarranted certainty. "
        "**Takeaway:** stop rewarding blind confidence in your evaluations today. "
        "How will your pipeline change?"
    )
    assert find_uncited_sentences(draft) == [
        "A model once cited a vaccine study that does not exist, with unwarranted certainty."
    ]


def test_citation_coverage():
    claims = [SimpleNamespace(source_ids=["S1"])]
    assert citation_coverage("a [S1] b [S2]", claims) == 0.5
    assert citation_coverage("no citations here", []) == 1.0