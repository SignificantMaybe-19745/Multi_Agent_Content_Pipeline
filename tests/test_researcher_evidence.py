"""Researcher evidence tests. No network, no LLM."""

from __future__ import annotations

import agents.researcher as researcher
from agents.evidence import is_near_duplicate, make_excerpt

PAGE_A = "HNSW builds layered proximity graphs for approximate search. " * 40
PAGE_B = "LSH hashes vectors into buckets so similar items collide. " * 40


def result(url: str, raw: str) -> dict:
    return {
        "title": f"Title {url}",
        "url": url,
        "content": "short snippet about vector search that is quite long indeed.",
        "score": 0.9,
        "raw_content": raw,
    }


def test_excerpt_has_no_ellipsis_and_ends_at_sentence() -> None:
    excerpt = make_excerpt(PAGE_A, 700)
    assert not excerpt.endswith("...")
    assert excerpt.endswith(".")
    assert len(excerpt) <= 700


def test_excerpt_short_text_unchanged() -> None:
    assert make_excerpt("One short sentence.", 700) == "One short sentence."


def test_near_duplicate_detected() -> None:
    assert is_near_duplicate(PAGE_A, PAGE_A)
    assert not is_near_duplicate(PAGE_A, PAGE_B)


def test_empty_text_is_not_a_duplicate() -> None:
    assert not is_near_duplicate("", PAGE_A)


def test_collect_sources_drops_near_duplicates(monkeypatch) -> None:
    payload = {
        "results": [
            result("https://a.test", PAGE_A),
            result("https://b.test", PAGE_A),
            result("https://c.test", PAGE_B),
        ]
    }
    monkeypatch.setattr(researcher, "search_web", lambda **kwargs: payload)

    sources = researcher.collect_sources(["q"], max_sources=10)

    assert [s.url for s in sources] == ["https://a.test", "https://c.test"]
    assert [s.id for s in sources] == ["S1", "S2"]


def test_collect_sources_keeps_full_text_and_clean_excerpt(monkeypatch) -> None:
    monkeypatch.setattr(
        researcher, "search_web", lambda **kwargs: {"results": [result("https://a.test", PAGE_A)]}
    )

    source = researcher.collect_sources(["q"], max_sources=1)[0]

    assert source.full_text == PAGE_A
    assert "..." not in source.excerpt
    assert source.excerpt.endswith(".")