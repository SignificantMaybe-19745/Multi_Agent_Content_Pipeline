"""Fixture roundtrip, zero-call researcher, and JSONL leak tests."""

from __future__ import annotations

import json

import pytest

import graph.nodes as nodes
from graph.config import PipelineConfig
from graph.fixtures import (
    FixtureMetadata,
    TopicFixture,
    fixture_from_dict,
    fixture_path_for,
    fixture_to_dict,
    load_fixture,
    save_fixture,
    slugify,
)
from graph.metrics import RunMetrics
from graph.state import PipelineState, Source
from scripts.run_pipeline import PipelineRunResult

SECRET = "FULL PAGE TEXT THAT MUST NEVER REACH RUN JSONL"
TOPIC = "How vector databases work"


def make_fixture() -> TopicFixture:
    return TopicFixture(
        topic=TOPIC,
        queries=["q1", "q2"],
        sources=[
            Source(
                id="S1",
                url="https://example.test/a",
                title="A",
                excerpt="Short display excerpt.",
                full_text=SECRET,
            )
        ],
        research_brief="A grounded brief [S1].",
        metadata=FixtureMetadata(
            provider="nvidia",
            model="test-model",
            research_prompt_tokens=100,
            research_completion_tokens=40,
            research_total_tokens=140,
            research_latency_seconds=2.5,
        ),
    )


def test_slugify_is_deterministic_and_safe() -> None:
    assert slugify(TOPIC) == "how-vector-databases-work"
    assert slugify("Why LLM Hallucinations are an evaluation problem.") == (
        "why-llm-hallucinations-are-an-evaluation-problem"
    )
    assert slugify("!!!") == "topic"


def test_roundtrip_preserves_full_text() -> None:
    fixture = make_fixture()
    restored = fixture_from_dict(fixture_to_dict(fixture))
    assert restored.sources[0].full_text == SECRET
    assert restored.metadata.research_total_tokens == 140


def test_plain_model_dump_drops_full_text() -> None:
    assert SECRET not in make_fixture().model_dump_json()


def test_save_and_load_roundtrip(tmp_path) -> None:
    path = fixture_path_for(tmp_path, TOPIC)
    save_fixture(path, make_fixture())

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["sources"][0]["full_text"] == SECRET

    loaded = load_fixture(path)
    assert loaded.sources[0].full_text == SECRET
    assert loaded.topic == TOPIC


def test_unsupported_version_rejected(tmp_path) -> None:
    path = tmp_path / "bad.json"
    payload = fixture_to_dict(make_fixture())
    payload["metadata"]["fixture_format_version"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_fixture(path)


def test_fixture_researcher_makes_no_search_or_llm_calls(monkeypatch, tmp_path) -> None:
    path = save_fixture(fixture_path_for(tmp_path, TOPIC), make_fixture())

    def boom(*args, **kwargs):
        raise AssertionError("fixture path must not call research or search")

    monkeypatch.setattr(nodes, "run_research", boom)
    monkeypatch.setattr("agents.search.search_web", boom)
    monkeypatch.setattr("agents.researcher.search_web", boom)

    state = PipelineState(
        topic=TOPIC, config=PipelineConfig(fixture_path=str(path))
    )
    update = nodes.researcher_node(state)

    assert update["sources"][0].full_text == SECRET
    assert update["research_brief"] == "A grounded brief [S1]."
    agents = {m.agent for m in update["metrics"]}
    assert agents == {"researcher", "researcher_origin"}
    origin = next(m for m in update["metrics"] if m.agent == "researcher_origin")
    assert origin.total_tokens == 140
    assert origin.latency_seconds == 2.5


def test_fixture_topic_mismatch_fails(monkeypatch, tmp_path) -> None:
    path = save_fixture(fixture_path_for(tmp_path, TOPIC), make_fixture())
    state = PipelineState(
        topic="A completely different topic", config=PipelineConfig(fixture_path=str(path))
    )
    update = nodes.researcher_node(state)
    assert update["status"] == "failed"
    assert update["failures"][0].agent == "researcher"


def test_run_jsonl_line_has_no_full_text() -> None:
    fixture = make_fixture()
    result = PipelineRunResult(
        topic=TOPIC,
        platform="medium",
        config=PipelineConfig(),
        status="accepted",
        router_reason="accepted",
        rounds_used=1,
        selected_round=1,
        final_draft="A draft [S1].",
        last_round_draft="A draft [S1].",
        sources=fixture.sources,
        claims=[],
        editor_feedback=None,
        unsupported_rate=0.0,
        contradicted_rate=0.0,
        fact_check_coverage=1.0,
        verification_error_claims=0,
        uncited_sentence_count=0,
        history=[],
        round_snapshots=[],
        warnings=[],
        failures=[],
        metrics=RunMetrics(),
        node_metrics=[],
        wall_clock_seconds=1.0,
    )

    line = result.model_dump_json()
    assert SECRET not in line
    assert "full_text" not in line