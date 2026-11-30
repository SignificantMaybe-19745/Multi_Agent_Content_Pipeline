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
    claims: list[dict[str, Any]] = Field(default_factory=list)
    editor_feedback: dict[str, Any] | None = None
    unsupported_rate: float | None = None
    contradicted_rate: float | None = None
    verification_error_claims: int = 0


def snapshot_rank(snapshot: RoundSnapshot) -> tuple[int, int, float, int]:
    """Lower is better: fewest contradicted, then unsupported+uncited,
    then highest editor score, then earliest round (cheaper, avoids drift)."""
    score = snapshot.editor_score if snapshot.editor_score is not None else 0.0
    return (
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