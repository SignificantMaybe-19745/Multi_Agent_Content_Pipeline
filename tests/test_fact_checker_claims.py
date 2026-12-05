import pytest

import agents.fact_checker as fc
from graph.state import Claim, Source, Verdict

DRAFT = (
    "**LLMs bluff because benchmarks reward guessing [S3].**\n\n"
    "Closed-rubric scoring keeps models in exam mode [S3][S5]. "
    "A model once cited a vaccine study that does not exist, with certainty.\n\n"
    "**Takeaway:** stop rewarding blind confidence in your evaluations today. "
    "Which trade-off will you pick?"
)
SOURCES = [Source(id="S1", url="https://x.test", title="t", excerpt="e")]


@pytest.fixture
def no_llm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LLM verification must not run")

    monkeypatch.setattr(fc, "verify_claim_batch", boom)


def test_sentence_extraction_covers_every_cited_sentence():
    claims = fc.extract_claims_by_sentence(DRAFT, {"S3", "S5"})
    assert [c.source_ids for c in claims] == [["S3"], ["S3", "S5"], []]
    assert claims[2].text.startswith("A model once")


def test_verdict_cache_skips_errors():
    ok = Claim(id="C1", text="Foo bar baz.", source_ids=["S1"], verdict=Verdict.SUPPORTED, reason="ok")
    bad = Claim(id="C2", text="Err.", source_ids=["S1"], verdict=Verdict.UNSUPPORTED,
                reason="Verification failed: boom")
    cache = fc.build_verdict_cache([ok, bad])
    assert list(cache) == [fc.claim_key("foo bar baz", ["S1"])]


def test_unchanged_claim_reuses_verdict_without_llm(no_llm):
    prior = [Claim(id="C1", text="Loops verify output.", source_ids=["S1"],
                   verdict=Verdict.SUPPORTED, reason="ok")]
    report = fc.run_fact_check(
        topic="t", platform="linkedin", draft="Loops verify output [S1].",
        sources=SOURCES, prior_claims=prior,
    )
    assert (report.reused_claims, report.supported, report.coverage) == (1, 1, 1.0)


def test_uncited_factual_sentence_is_unsupported_without_llm(no_llm):
    report = fc.run_fact_check(
        topic="t", platform="linkedin",
        draft="A model once cited a vaccine study that does not exist, with certainty.",
        sources=SOURCES,
    )
    assert report.unsupported == 1


def test_unknown_extraction_mode_raises():
    with pytest.raises(ValueError):
        fc.run_fact_check(topic="t", platform="linkedin", draft="x y z.", sources=SOURCES,
                          extraction_mode="nope")