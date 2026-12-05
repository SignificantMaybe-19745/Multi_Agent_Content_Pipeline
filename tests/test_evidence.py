"""Evidence module tests. Pure: no network, no LLM."""

from __future__ import annotations

from types import SimpleNamespace

from agents.evidence import (
    build_evidence_block,
    clean_page_text,
    score_passages,
    select_passages,
    select_source_evidence,
    split_passages,
)

P_EFSEARCH = "Tuning efSearch controls the candidate queue depth during HNSW traversal. " * 6
P_STORAGE = "Vector databases persist embeddings and expose a similarity search interface. " * 6
P_NPROBE = "Setting nprobe to 32 probes thirty two clusters before scanning inverted lists. " * 6

PAGE = f"{P_STORAGE}\n\n{P_EFSEARCH}\n\n{P_NPROBE}"


def source(sid: str = "S1", full_text: str = PAGE, excerpt: str = "short excerpt text") -> SimpleNamespace:
    return SimpleNamespace(
        id=sid,
        url=f"https://example.test/{sid}",
        title=f"Source {sid}",
        excerpt=excerpt,
        full_text=full_text,
    )


def test_split_passages_respects_paragraphs_and_order() -> None:
    passages = split_passages(PAGE)
    assert len(passages) == 3
    assert [p.index for p in passages] == [0, 1, 2]
    assert "efSearch" in passages[1].text


def test_specific_term_ranks_first() -> None:
    chosen = select_passages(PAGE, "efSearch tuning", budget_chars=500)
    assert len(chosen) == 1
    assert "efSearch" in chosen[0].text


def test_query_number_ranks_first() -> None:
    chosen = select_passages(PAGE, "nprobe 32", budget_chars=500)
    assert len(chosen) == 1
    assert "32" in chosen[0].text


def test_selection_returns_page_order() -> None:
    chosen = select_passages(PAGE, "efSearch nprobe 32", budget_chars=1000)
    assert [p.index for p in chosen] == sorted(p.index for p in chosen)


def test_budget_is_respected() -> None:
    chosen = select_passages(PAGE, "HNSW", budget_chars=900)
    total = sum(len(p.text) for p in chosen) + 2 * (len(chosen) - 1)
    assert total <= 900


def test_block_total_budget_is_respected() -> None:
    sources = [source("S1"), source("S2"), source("S3")]
    block = build_evidence_block(sources, "HNSW", per_source_chars=600, total_chars=900)
    assert len(block) <= 900
    assert block.startswith("[S1]")


def test_output_is_deterministic() -> None:
    first = build_evidence_block([source()], "efSearch", 600, 1200)
    second = build_evidence_block([source()], "efSearch", 600, 1200)
    assert first == second


def test_missing_full_text_falls_back_to_excerpt() -> None:
    src = source(full_text="", excerpt="fallback excerpt content here")
    assert select_source_evidence(src, "query", 12) == "fallback exc"


def test_excerpt_mode_matches_legacy_slice() -> None:
    src = source(excerpt="legacy excerpt " * 40)
    for budget in (100, 600, 1200):
        assert select_source_evidence(src, "query", budget, mode="excerpt") == src.excerpt[:budget]


def test_junk_passages_are_dropped() -> None:
    junk = "Cookie policy Privacy policy Terms of service All rights reserved subscribe now. " * 3
    passages = split_passages(f"{junk}\n\n{P_EFSEARCH}")
    assert all("Cookie policy" not in p.text for p in passages)


def test_clean_page_text_preserves_paragraphs_and_drops_chrome() -> None:
    raw = "First   paragraph text.\nCookie policy\n\nSecond\tparagraph text.\n\n\n\nThird."
    cleaned = clean_page_text(raw)
    assert "Cookie policy" not in cleaned
    assert "\n\n" in cleaned
    assert "First paragraph text." in cleaned


def test_clean_page_text_caps_without_ellipsis() -> None:
    cleaned = clean_page_text("A" * 50_000, cap=1000)
    assert len(cleaned) <= 1000
    assert not cleaned.endswith("...")


def test_empty_query_still_returns_passages() -> None:
    scored = score_passages(split_passages(PAGE), "")
    assert len(scored) == 3
    assert all(p.score == 0.0 for p in scored)