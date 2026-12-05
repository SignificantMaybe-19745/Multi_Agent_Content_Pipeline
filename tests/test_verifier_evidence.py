"""Per-claim verifier evidence and quote-guardrail tests. No real LLM calls."""

from __future__ import annotations

import pytest

import agents.fact_checker as fc
from graph.config import QUOTE_NOT_FOUND_REASON
from graph.state import Source, Verdict

PAGE_A = "Alpha graphs build layered proximity structures for fast approximate search. " * 20
PAGE_B = "Beta hashing places similar vectors into shared buckets with high probability. " * 20
QUOTE_A = "Alpha graphs build layered proximity structures for fast approximate search."
QUOTE_B = "Beta hashing places similar vectors into shared buckets with high probability."


def source(sid: str, page: str) -> Source:
    return Source(
        id=sid,
        url=f"https://example.test/{sid}",
        title=f"Source {sid}",
        excerpt="short excerpt that lacks the specific detail",
        full_text=page,
    )


@pytest.fixture
def sources() -> dict[str, Source]:
    return {"S1": source("S1", PAGE_A), "S2": source("S2", PAGE_B)}


def capture(monkeypatch, results: list[dict]) -> dict:
    """Patch the structured LLM call to record the prompt and return results."""
    seen: dict = {}

    def fake(schema, messages, **kwargs):
        seen["system"] = messages[0].content
        seen["human"] = messages[1].content
        return fc.VerificationBatch.model_validate({"results": results}), "fake-model"

    monkeypatch.setattr(fc, "invoke_structured_with_fallback", fake)
    return seen


def test_each_claim_sees_only_its_own_sources(monkeypatch, sources) -> None:
    seen = capture(
        monkeypatch,
        [
            {"claim_id": "C1", "verdict": "SUPPORTED", "reason": "ok", "quote": QUOTE_A},
            {"claim_id": "C2", "verdict": "SUPPORTED", "reason": "ok", "quote": QUOTE_B},
        ],
    )
    claims = [
        fc.PendingClaim(id="C1", text="Alpha graphs are layered", source_ids=["S1"]),
        fc.PendingClaim(id="C2", text="Beta hashing shares buckets", source_ids=["S2"]),
    ]

    fc.verify_claim_batch(claims, sources)

    human = seen["human"]
    block_c1 = human.split("CLAIM C2")[0]
    block_c2 = human.split("CLAIM C2")[1]
    assert "[S1]" in block_c1 and "[S2]" not in block_c1
    assert "[S2]" in block_c2 and "[S1]" not in block_c2


def test_evidence_comes_from_passages_not_excerpt(monkeypatch, sources) -> None:
    seen = capture(
        monkeypatch,
        [{"claim_id": "C1", "verdict": "SUPPORTED", "reason": "ok", "quote": QUOTE_A}],
    )
    fc.verify_claim_batch(
        [fc.PendingClaim(id="C1", text="layered proximity structures", source_ids=["S1"])],
        sources,
    )
    assert "layered proximity structures" in seen["human"]
    assert "short excerpt that lacks" not in seen["human"]


def test_fabricated_quote_downgrades_supported(monkeypatch, sources) -> None:
    capture(
        monkeypatch,
        [
            {
                "claim_id": "C1",
                "verdict": "SUPPORTED",
                "reason": "looks fine",
                "quote": "A sentence that exists in no source whatsoever.",
            }
        ],
    )
    checked, failures = fc.verify_claim_batch(
        [fc.PendingClaim(id="C1", text="Alpha graphs are layered", source_ids=["S1"])],
        sources,
    )
    assert checked[0].verdict == Verdict.UNSUPPORTED
    assert checked[0].reason == QUOTE_NOT_FOUND_REASON
    assert failures == 0


def test_missing_quote_downgrades_supported(monkeypatch, sources) -> None:
    capture(
        monkeypatch,
        [{"claim_id": "C1", "verdict": "SUPPORTED", "reason": "ok", "quote": None}],
    )
    checked, _ = fc.verify_claim_batch(
        [fc.PendingClaim(id="C1", text="Alpha graphs are layered", source_ids=["S1"])],
        sources,
    )
    assert checked[0].reason == QUOTE_NOT_FOUND_REASON


def test_verbatim_quote_passes(monkeypatch, sources) -> None:
    capture(
        monkeypatch,
        [{"claim_id": "C1", "verdict": "SUPPORTED", "reason": "ok", "quote": QUOTE_A}],
    )
    checked, _ = fc.verify_claim_batch(
        [fc.PendingClaim(id="C1", text="Alpha graphs are layered", source_ids=["S1"])],
        sources,
    )
    assert checked[0].verdict == Verdict.SUPPORTED
    assert checked[0].quote == QUOTE_A


def test_quote_failure_is_not_a_verification_error() -> None:
    assert fc.is_verification_error(QUOTE_NOT_FOUND_REASON) is False


def test_unsupported_verdict_skips_quote_check(monkeypatch, sources) -> None:
    capture(
        monkeypatch,
        [{"claim_id": "C1", "verdict": "UNSUPPORTED", "reason": "detail missing", "quote": None}],
    )
    checked, _ = fc.verify_claim_batch(
        [fc.PendingClaim(id="C1", text="Alpha graphs are layered", source_ids=["S1"])],
        sources,
    )
    assert checked[0].reason == "detail missing"


def test_plan_batches_respects_prompt_limit() -> None:
    claims = [
        fc.PendingClaim(id=f"C{i}", text="x" * 200, source_ids=["S1"]) for i in range(1, 11)
    ]
    batches = fc.plan_batches(
        claims, batch_size=5, evidence_chars_per_claim=1400, max_prompt_chars=6000
    )
    assert sum(len(b) for b in batches) == 10
    assert all(len(b) <= 2 for b in batches)


def test_plan_batches_respects_batch_size() -> None:
    claims = [fc.PendingClaim(id=f"C{i}", text="short", source_ids=["S1"]) for i in range(1, 8)]
    batches = fc.plan_batches(claims, batch_size=3, evidence_chars_per_claim=100, max_prompt_chars=100_000)
    assert [len(b) for b in batches] == [3, 3, 1]


def test_abbreviation_does_not_split_sentence() -> None:
    from agents.citations import split_sentences

    text = "Types include intrinsic vs. extrinsic hallucination and factuality checks."
    assert split_sentences(text) == [text]