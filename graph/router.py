"""Pure routing logic for the content pipeline.

No LLM calls, no I/O, no graph imports. decide_route(state, config) is a total,
deterministic function so every branch is unit-testable in isolation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from graph.config import PipelineConfig
from graph.state import HistoryEvent, PipelineState, Verdict

RouterAction = Literal["revise", "end"]
RouterReason = Literal[
    "factual_fix",
    "quality_fix",
    "plateau",
    "accepted",
    "max_rounds_reached",
    "failed",
]

ROUTER_NODE_NAME = "router"


class RouterDecision(BaseModel):
    """Outcome of one routing evaluation."""

    action: RouterAction
    reason: RouterReason
    status: Literal["running", "accepted", "plateau", "max_rounds_reached", "failed"]
    explanation: str
    supported_count: int = 0
    unsupported_count: int = 0
    contradicted_count: int = 0
    editor_score: float | None = None
    score_improvement: float | None = None


def count_claim_verdicts(state: PipelineState) -> tuple[int, int, int]:
    """Return (supported, unsupported, contradicted) counts from state.claims."""
    supported = 0
    unsupported = 0
    contradicted = 0

    for claim in state.claims:
        if claim.verdict == Verdict.SUPPORTED:
            supported += 1
        elif claim.verdict == Verdict.UNSUPPORTED:
            unsupported += 1
        elif claim.verdict == Verdict.CONTRADICTED:
            contradicted += 1

    return supported, unsupported, contradicted


def current_editor_score(state: PipelineState) -> float | None:
    """Return the latest editor overall_score, or None when unavailable."""
    if state.editor_feedback is None:
        return None
    return state.editor_feedback.overall_score


def score_improvement(state: PipelineState) -> float | None:
    """Return current minus previous editor score, or None if not comparable."""
    scores = state.editor_score_history
    if len(scores) >= 2:
        return round(scores[-1] - scores[-2], 4)
    return None


def decide_route(state: PipelineState, config: PipelineConfig) -> RouterDecision:
    """Decide whether to revise the draft or end the run.

    Priority order (first match wins):
        0. Any node failure -> end, status "failed".
        1. round >= max_rounds -> end, status "max_rounds_reached".
        2. Any CONTRADICTED claim -> revise, reason "factual_fix".
        3. Any UNSUPPORTED claim or uncited sentence -> revise, reason "quality_fix".
        4. Score improvement < plateau_epsilon -> end, status "plateau".
        5. Editor score < min_editor_score -> revise, reason "quality_fix".
        6. Otherwise -> end, status "accepted".

    Plateau is checked before the score threshold so a stuck sub-threshold score
    does not loop forever. Contradicted/unsupported/uncited issues still force a
    revision first, so plateau only stops score-chasing.
    """
    supported, unsupported, contradicted = count_claim_verdicts(state)
    editor_score = current_editor_score(state)
    improvement = score_improvement(state)
    uncited = state.uncited_sentence_count

    counts = {
        "supported_count": supported,
        "unsupported_count": unsupported,
        "contradicted_count": contradicted,
        "editor_score": editor_score,
        "score_improvement": improvement,
    }

    if state.failures:
        failed_agents = ", ".join(sorted({failure.agent for failure in state.failures}))
        return RouterDecision(
            action="end",
            reason="failed",
            status="failed",
            explanation=f"Node failure in: {failed_agents}.",
            **counts,
        )

    if state.round >= config.max_rounds:
        return RouterDecision(
            action="end",
            reason="max_rounds_reached",
            status="max_rounds_reached",
            explanation=(
                f"Round {state.round} reached max_rounds={config.max_rounds}; "
                "stopping regardless of remaining issues."
            ),
            **counts,
        )

    if contradicted > 0:
        return RouterDecision(
            action="revise",
            reason="factual_fix",
            status="running",
            explanation=f"{contradicted} contradicted claim(s) require a factual fix.",
            **counts,
        )

    if unsupported > 0 or uncited > 0:
        parts = []
        if unsupported:
            parts.append(f"{unsupported} unsupported claim(s)")
        if uncited:
            parts.append(f"{uncited} uncited sentence(s)")
        return RouterDecision(
            action="revise",
            reason="quality_fix",
            status="running",
            explanation=" and ".join(parts) + " require citation or removal.",
            **counts,
        )

    if improvement is not None and improvement < config.plateau_epsilon:
        return RouterDecision(
            action="end",
            reason="plateau",
            status="plateau",
            explanation=(
                f"Score improvement {improvement} below epsilon "
                f"{config.plateau_epsilon}; stopping."
            ),
            **counts,
        )

    if editor_score is not None and editor_score < config.min_editor_score:
        return RouterDecision(
            action="revise",
            reason="quality_fix",
            status="running",
            explanation=(
                f"Editor score {editor_score} below threshold "
                f"{config.min_editor_score}."
            ),
            **counts,
        )

    return RouterDecision(
        action="end",
        reason="accepted",
        status="accepted",
        explanation="No contradicted or unsupported claims and editor score acceptable.",
        **counts,
    )


def to_history_event(state: PipelineState, decision: RouterDecision) -> HistoryEvent:
    """Convert a RouterDecision into the history entry appended by the router node."""
    return HistoryEvent(
        round=state.round,
        node=ROUTER_NODE_NAME,
        decision=decision.action,
        reason=decision.reason,
        supported_count=decision.supported_count,
        unsupported_count=decision.unsupported_count,
        contradicted_count=decision.contradicted_count,
        editor_score=decision.editor_score,
        score_improvement=decision.score_improvement,
        detail=decision.explanation,
    )