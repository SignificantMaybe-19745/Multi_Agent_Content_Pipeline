"""Writer evidence tests. No LLM calls."""

from __future__ import annotations

from agents.writer import _build_source_reference, build_revision_messages
from agents.writer import FlaggedClaim
from graph.state import Source

P_EFSEARCH = "Tuning efSearch controls the candidate queue depth during HNSW traversal. " * 8
P_OTHER = "Vector databases persist embeddings and expose a similarity search interface. " * 8


def source(sid: str, full_text: str) -> Source:
    return Source(
        id=sid,
        url=f"https://example.test/{sid}",
        title=f"Source {sid}",
        excerpt="legacy excerpt content " * 60,
        full_text=full_text,
    )


def test_source_reference_uses_relevant_passage() -> None:
    block = _build_source_reference([source("S1", P_OTHER + "\n\n" + P_EFSEARCH)], query="efSearch")
    assert "efSearch" in block
    assert block.startswith("[S1]")


def test_source_reference_respects_total_budget() -> None:
    sources = [source(f"S{i}", P_EFSEARCH) for i in range(1, 6)]
    block = _build_source_reference(sources, query="efSearch", total_chars=2000)
    assert len(block) <= 2000


def test_excerpt_mode_reproduces_legacy_slice() -> None:
    src = source("S1", P_EFSEARCH)
    block = _build_source_reference([src], query="efSearch", per_source_chars=600, mode="excerpt")
    assert src.excerpt[:600] in block


def test_revision_evidence_only_includes_cited_sources() -> None:
    sources = [source("S1", P_OTHER), source("S2", P_EFSEARCH)]
    flagged = [
        FlaggedClaim(
            claim_id="C1",
            text="efSearch controls queue depth",
            verdict="UNSUPPORTED",
            source_ids=["S2"],
        )
    ]

    messages = build_revision_messages(
        topic="vector databases",
        platform="medium",
        current_draft="Draft body.",
        sources=sources,
        flagged_claims=flagged,
        editor_notes=[],
    )
    human = messages[1].content

    assert "[S2]" in human
    assert "[S1]" not in human
    assert "efSearch" in human


def test_revision_caps_flagged_claims() -> None:
    flagged = [
        FlaggedClaim(claim_id=f"C{i}", text=f"claim {i}", verdict="UNSUPPORTED", source_ids=["S1"])
        for i in range(1, 21)
    ]
    messages = build_revision_messages(
        topic="t",
        platform="linkedin",
        current_draft="Draft.",
        sources=[source("S1", P_EFSEARCH)],
        flagged_claims=flagged,
        editor_notes=[],
        max_flagged=8,
    )
    human = messages[1].content
    assert "[C8]" in human
    assert "[C9]" not in human