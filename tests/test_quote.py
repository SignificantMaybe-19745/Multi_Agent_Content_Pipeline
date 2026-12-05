"""Quote guardrail tests. Pure: no LLM, no network."""

from __future__ import annotations

from agents.quotes import normalize_for_match, quote_found_in_sources

SOURCE = (
    "HaluEval provides 35,000 generated and human-annotated samples across QA, "
    "dialogue, and summarization. The pipeline uses sampling-then-filtering."
)


def test_normalization_unifies_typography() -> None:
    assert normalize_for_match("“HNSW” — fast") == '"hnsw" - fast'
    assert normalize_for_match("  a   b  ") == "a b"


def test_verbatim_quote_found() -> None:
    assert quote_found_in_sources("35,000 generated and human-annotated samples", [SOURCE])


def test_whitespace_and_case_differences_pass() -> None:
    assert quote_found_in_sources("HALUEVAL   provides 35,000 generated", [SOURCE])


def test_curly_quote_and_dash_differences_pass() -> None:
    source = "The system is “real-time” — always."
    assert quote_found_in_sources('"real-time" - always', [source])


def test_fabricated_quote_rejected() -> None:
    assert not quote_found_in_sources(
        "This sentence appears nowhere in any source document at all.", [SOURCE]
    )


def test_empty_quote_rejected() -> None:
    assert not quote_found_in_sources(None, [SOURCE])
    assert not quote_found_in_sources("   ", [SOURCE])


def test_quote_from_other_source_rejected() -> None:
    other = "Beta hashing places similar vectors into shared buckets."
    assert not quote_found_in_sources("Beta hashing places similar vectors", [SOURCE])
    assert quote_found_in_sources("Beta hashing places similar vectors", [SOURCE, other])


def test_near_verbatim_passes_fuzzy() -> None:
    quote = "HaluEval provides 35,000 generated and human annotated samples across QA"
    assert quote_found_in_sources(quote, [SOURCE])