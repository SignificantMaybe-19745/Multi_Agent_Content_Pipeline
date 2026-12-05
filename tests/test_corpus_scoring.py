"""Corpus-scope scoring tests. No real LLM calls."""

from __future__ import annotations

import agents.fact_checker as fc
from agents.evidence import rank_sources_by_relevance
from graph.state import Source, Verdict

PAGE_A = "Alpha graphs build layered proximity structures for fast approximate search. " * 20
PAGE_B = "Beta hashing places similar vectors into shared buckets with high probability. " * 20
QUOTE_A = "Alpha graphs build layered proximity structures for fast approximate search."


def source(sid: str, page: str) -> Source:
    return Source(
        id=sid, url=f"https://example.test/{sid}", title=sid,
        excerpt="irrelevant short excerpt", full_text=page,
    )


def test_rank_sources_prefers_relevant_page() -> None:
    sources = [source("S1", PAGE_B), source("S2", PAGE_A)]
    ranked = rank_sources_by_relevance(sources, "layered proximity structures", top_k=1)
    assert [s.id for s in ranked] == ["S2"]


def test_rank_sources_is_deterministic() -> None:
    sources = [source("S1", PAGE_A), source("S2", PAGE_A)]
    first = rank_sources_by_relevance(sources, "layered", top_k=2)
    second = rank_sources_by_relevance(sources, "layered", top_k=2)
    assert [s.id for s in first] == [s.id for s in second] == ["S1", "S2"]


def test_uncited_claim_gets_candidates_in_all_scope(monkeypatch) -> None:
    sources = [source("S1", PAGE_A), source("S2", PAGE_B)]
    seen: dict = {}

    def fake(schema, messages, **kwargs):
        seen["human"] = messages[1].content
        claim_id = "C1"
        return fc.VerificationBatch.model_validate(
            {"results": [{"claim_id": claim_id, "verdict": "SUPPORTED",
                          "reason": "ok", "quote": QUOTE_A}]}
        ), "fake"

    monkeypatch.setattr(fc, "invoke_structured_with_fallback", fake)

    report = fc.run_fact_check(
        topic="t",
        platform="medium",
        draft="Alpha graphs build layered proximity structures for fast search.",
        sources=sources,
        source_scope="all",
        scoring_candidate_sources=1,
    )

    assert report.total_claims == 1
    assert report.claims[0].source_ids == ["S1"]
    assert report.claims[0].verdict == Verdict.SUPPORTED
    assert report.unsupported_rate == 0.0


def test_cited_scope_leaves_uncited_claim_unsupported(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("cited scope must not verify an uncited claim")

    monkeypatch.setattr(fc, "invoke_structured_with_fallback", boom)

    report = fc.run_fact_check(
        topic="t",
        platform="medium",
        draft="Alpha graphs build layered proximity structures for fast search.",
        sources=[source("S1", PAGE_A)],
        source_scope="cited",
    )
    assert report.unsupported == 1
    assert report.claims[0].source_ids == []