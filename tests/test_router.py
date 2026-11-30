"""Unit tests for the pure router. No LLM calls, no network, no graph compile."""

from __future__ import annotations

import pytest

from graph.config import PipelineConfig, get_config
from graph.metrics import NodeFailure
from graph.router import (
    count_claim_verdicts,
    current_editor_score,
    decide_route,
    score_improvement,
    to_history_event,
)
from graph.state import (
    Claim,
    EditorFeedback,
    EditorScores,
    PipelineState,
    Verdict,
)

TOPIC = "Why AI agents need evaluation loops"
SCORE_THRESHOLD = 4.0
EPSILON = 0.25


def make_claims(
    supported: int = 0,
    unsupported: int = 0,
    contradicted: int = 0,
) -> list[Claim]:
    """Build hand-made claims with the requested verdict distribution."""
    claims: list[Claim] = []
    index = 1

    for verdict, count in (
        (Verdict.SUPPORTED, supported),
        (Verdict.UNSUPPORTED, unsupported),
        (Verdict.CONTRADICTED, contradicted),
    ):
        for _ in range(count):
            claims.append(
                Claim(
                    id=f"C{index}",
                    text=f"claim {index}",
                    source_ids=["S1"],
                    verdict=verdict,
                    reason="hand-built for test",
                )
            )
            index += 1

    return claims


def make_feedback(score: float) -> EditorFeedback:
    """Build editor feedback with a given overall score."""
    return EditorFeedback(
        scores=EditorScores(clarity=4, density=4, structure=4, tone_fit=4),
        overall_score=score,
        must_fix=[],
        suggestions=[],
    )


def make_state(
    *,
    round_number: int = 1,
    claims: list[Claim] | None = None,
    editor_score: float | None = None,
    score_history: list[float] | None = None,
    failures: list[NodeFailure] | None = None,
) -> PipelineState:
    """Build a PipelineState without touching any agent."""
    return PipelineState(
        topic=TOPIC,
        round=round_number,
        claims=claims if claims is not None else [],
        editor_feedback=make_feedback(editor_score) if editor_score is not None else None,
        editor_score_history=score_history if score_history is not None else [],
        failures=failures if failures is not None else [],
    )


@pytest.fixture
def config() -> PipelineConfig:
    """Full-pipeline config with a known threshold and epsilon."""
    return PipelineConfig(
        config_name="test",
        max_rounds=3,
        min_editor_score=SCORE_THRESHOLD,
        plateau_epsilon=EPSILON,
    )


def test_max_rounds_takes_priority_over_contradicted(config: PipelineConfig) -> None:
    state = make_state(
        round_number=3,
        claims=make_claims(contradicted=2, unsupported=3),
        editor_score=1.0,
    )
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "max_rounds_reached"
    assert decision.status == "max_rounds_reached"
    assert decision.contradicted_count == 2


def test_contradicted_claims_trigger_factual_fix(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(supported=3, unsupported=2, contradicted=1),
        editor_score=1.0,
    )
    decision = decide_route(state, config)
    assert decision.action == "revise"
    assert decision.reason == "factual_fix"
    assert decision.status == "running"
    assert decision.contradicted_count == 1
    assert decision.unsupported_count == 2
    assert decision.supported_count == 3


def test_unsupported_claims_trigger_quality_fix(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(supported=5, unsupported=2),
        editor_score=5.0,
    )
    decision = decide_route(state, config)
    assert decision.action == "revise"
    assert decision.reason == "quality_fix"
    assert decision.unsupported_count == 2


def test_low_editor_score_triggers_quality_fix(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(supported=5),
        editor_score=SCORE_THRESHOLD - 0.5,
        score_history=[3.0, 3.5],
    )
    decision = decide_route(state, config)
    assert decision.action == "revise"
    assert decision.reason == "quality_fix"
    assert decision.editor_score == pytest.approx(3.5)


def test_plateau_ends_run(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=6),
        editor_score=4.5,
        score_history=[4.45, 4.5],
    )
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "plateau"
    assert decision.status == "plateau"
    assert decision.score_improvement == pytest.approx(0.05)


def test_score_drop_with_clean_claims_is_plateau(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=4),
        editor_score=4.2,
        score_history=[4.6, 4.2],
    )
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "plateau"
    assert decision.score_improvement == pytest.approx(-0.4)


def test_improvement_above_epsilon_is_accepted(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=6),
        editor_score=4.8,
        score_history=[4.0, 4.8],
    )
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "accepted"
    assert decision.status == "accepted"


def test_first_round_without_history_is_accepted(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(supported=4),
        editor_score=4.5,
        score_history=[4.5],
    )
    decision = decide_route(state, config)
    assert decision.score_improvement is None
    assert decision.reason == "accepted"


def test_editor_disabled_skips_score_checks(config: PipelineConfig) -> None:
    no_editor = config.model_copy(update={"enable_editor": False})
    state = make_state(
        round_number=1,
        claims=make_claims(supported=3),
        editor_score=None,
    )
    decision = decide_route(state, no_editor)
    assert decision.editor_score is None
    assert decision.action == "end"
    assert decision.reason == "accepted"


def test_fact_checker_disabled_uses_editor_only() -> None:
    editor_only = get_config("B")
    state = make_state(
        round_number=1,
        claims=[],
        editor_score=editor_only.min_editor_score - 1.0,
    )
    decision = decide_route(state, editor_only)
    assert decision.action == "revise"
    assert decision.reason == "quality_fix"


def test_no_evaluators_and_no_claims_is_accepted(config: PipelineConfig) -> None:
    state = make_state(round_number=1)
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "accepted"


def test_node_failure_short_circuits_to_failed(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(contradicted=1),
        failures=[
            NodeFailure(
                agent="fact_checker",
                round=1,
                error="rate limit",
                error_type="RuntimeError",
            )
        ],
    )
    decision = decide_route(state, config)
    assert decision.action == "end"
    assert decision.reason == "failed"
    assert decision.status == "failed"
    assert "fact_checker" in decision.explanation


def test_max_rounds_one_ends_immediately() -> None:
    single_round = get_config("D")
    state = make_state(round_number=1, claims=make_claims(supported=5), editor_score=5.0)
    decision = decide_route(state, single_round)
    assert single_round.max_rounds == 1
    assert decision.reason == "max_rounds_reached"


def test_history_event_carries_counts_and_score(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=2, unsupported=1, contradicted=1),
        editor_score=3.9,
        score_history=[3.5, 3.9],
    )
    decision = decide_route(state, config)
    event = to_history_event(state, decision)

    assert event.node == "router"
    assert event.round == 2
    assert event.decision == "revise"
    assert event.reason == "factual_fix"
    assert event.supported_count == 2
    assert event.unsupported_count == 1
    assert event.contradicted_count == 1
    assert event.editor_score == pytest.approx(3.9)
    assert event.score_improvement == pytest.approx(0.4)


def test_helper_functions_are_consistent(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=1, unsupported=2, contradicted=3),
        editor_score=4.1,
        score_history=[4.0, 4.1],
    )
    assert count_claim_verdicts(state) == (1, 2, 3)
    assert current_editor_score(state) == pytest.approx(4.1)
    assert score_improvement(state) == pytest.approx(0.1)


def test_default_state_construction_is_backward_compatible() -> None:
    state = PipelineState(topic=TOPIC)
    assert state.round == 0
    assert state.status == "running"
    assert state.metrics == []
    assert state.history == []
    assert state.config.max_rounds == 3

def test_plateau_stops_before_score_threshold(config: PipelineConfig) -> None:
    state = make_state(
        round_number=2,
        claims=make_claims(supported=4),
        editor_score=3.75,
        score_history=[3.75, 3.75],
    )
    cfg = config.model_copy(update={"min_editor_score": 4.0, "plateau_epsilon": 0.1})
    decision = decide_route(state, cfg)
    assert (decision.action, decision.reason) == ("end", "plateau")


def test_uncited_sentences_trigger_quality_fix(config: PipelineConfig) -> None:
    state = make_state(
        round_number=1,
        claims=make_claims(supported=4),
        editor_score=5.0,
    )
    state.uncited_sentence_count = 2
    decision = decide_route(state, config)
    assert (decision.action, decision.reason) == ("revise", "quality_fix")