from agents.writer import _extract_cited_ids, _validate_citations, find_uncited_sentences


def test_extracts_all_citation_styles():
    text = "a [S1,S2] b [S3][S4]. c [S1, S9]"
    assert _extract_cited_ids(text) == ["S1", "S2", "S3", "S4", "S9"]


def test_invalid_id_inside_multicite_is_caught():
    assert _validate_citations("x [S1,S99]", {"S1"}) == ["S99"]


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