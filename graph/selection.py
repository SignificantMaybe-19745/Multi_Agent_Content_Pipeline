"""Per-round snapshots and best-round selection. Pure: no LLM calls, no I/O.

Snapshots store claims/editor_feedback as JSON dicts so this module does not
import graph.state (avoids a circular import). The finalize node deserializes them.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RoundSnapshot(BaseModel):
    """What a round produced, captured before the router decides."""

    round: int
    draft: str
    supported_count: int = 0
    unsupported_count: int = 0
    contradicted_count: int = 0
    uncited_count: int = 0
    editor_score: float | None = None
    coverage: float | None = None
    claims: list[dict[str, Any]] = Field(default_factory=list)
    editor_feedback: dict[str, Any] | None = None
    unsupported_rate: float | None = None
    contradicted_rate: float | None = None
    verification_error_claims: int = 0

def _snapshot_penalty(snapshot: RoundSnapshot) -> int:
    """Degenerate snapshots must never outrank a real draft.

    2 = empty draft. 1 = fact-checker ran but produced no claims.
    0 = usable. Config B (no fact-checker) has coverage=None and is not penalised.
    """
    if not snapshot.draft.strip():
        return 2
    if snapshot.coverage is not None and not snapshot.claims:
        return 1
    return 0


def snapshot_rank(snapshot: RoundSnapshot) -> tuple[int, int, int, float, int]:
    """Lower is better: validity first, then fewest contradicted, then
    unsupported+uncited, then highest editor score, then earliest round."""
    score = snapshot.editor_score if snapshot.editor_score is not None else 0.0
    return (
        _snapshot_penalty(snapshot),
        snapshot.contradicted_count,
        snapshot.unsupported_count + snapshot.uncited_count,
        -score,
        snapshot.round,
    )


def select_best_snapshot(snapshots: list[RoundSnapshot]) -> RoundSnapshot | None:
    """Return the best round's snapshot, or None if there are none."""
    if not snapshots:
        return None
    return min(snapshots, key=snapshot_rank)

def test_empty_draft_never_wins():
    real = RoundSnapshot(round=1, draft="real content", unsupported_count=25,
                         editor_score=3.75, coverage=1.0,
                         claims=[{"id": "C1"}])
    empty = RoundSnapshot(round=2, draft="", editor_score=1.0, coverage=1.0)
    assert select_best_snapshot([real, empty]).round == 1