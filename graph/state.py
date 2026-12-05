from __future__ import annotations

import operator
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field

from graph.config import PipelineConfig
from graph.metrics import NodeFailure, NodeMetric
from graph.selection import RoundSnapshot


class Platform(str, Enum):
    linkedin = "linkedin"
    medium = "medium"


class Source(BaseModel):
    """A research source.

    excerpt is short display text. full_text is cleaned page text used for
    evidence selection; it is excluded from dumps so it never reaches
    data/runs/*.jsonl. Fixture writers must serialise it explicitly.
    """

    id: str = Field(description="Stable source id like S1, S2, S3")
    url: str
    title: str
    excerpt: str
    full_text: str = Field(default="", exclude=True)


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"


class Claim(BaseModel):
    id: str
    text: str
    source_ids: list[str] = Field(default_factory=list)
    verdict: Optional[Verdict] = None
    reason: Optional[str] = None
    quote: Optional[str] = None
    quote_verified: Optional[bool] = None


class EditorScores(BaseModel):
    clarity: int = Field(ge=1, le=5)
    density: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    tone_fit: int = Field(ge=1, le=5)


class EditorFeedback(BaseModel):
    scores: EditorScores
    overall_score: float = Field(ge=1, le=5)
    must_fix: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class HistoryEvent(BaseModel):
    round: int
    node: str
    decision: str
    reason: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    supported_count: Optional[int] = None
    unsupported_count: Optional[int] = None
    contradicted_count: Optional[int] = None
    editor_score: Optional[float] = None
    score_improvement: Optional[float] = None
    detail: Optional[str] = None


class PipelineState(BaseModel):
    topic: str
    platform: Platform = Platform.linkedin

    config: PipelineConfig = Field(default_factory=PipelineConfig)

    sources: list[Source] = Field(default_factory=list)
    research_brief: Optional[str] = None

    draft: Optional[str] = None
    claims: list[Claim] = Field(default_factory=list)
    editor_feedback: Optional[EditorFeedback] = None

    unsupported_rate: Optional[float] = None
    contradicted_rate: Optional[float] = None
    fact_check_coverage: Optional[float] = None
    verification_error_claims: int = 0
    quote_failures: int = 0
    uncited_sentence_count: int = 0

    round: int = 0
    max_rounds: int = 3

    history: Annotated[list[HistoryEvent], operator.add] = Field(default_factory=list)
    metrics: Annotated[list[NodeMetric], operator.add] = Field(default_factory=list)
    warnings: Annotated[list[str], operator.add] = Field(default_factory=list)
    failures: Annotated[list[NodeFailure], operator.add] = Field(default_factory=list)
    editor_score_history: Annotated[list[float], operator.add] = Field(default_factory=list)
    round_snapshots: Annotated[list[RoundSnapshot], operator.add] = Field(default_factory=list)

    router_action: Optional[Literal["revise", "end"]] = None
    router_reason: Optional[str] = None
    selected_round: Optional[int] = None
    last_round_draft: Optional[str] = None

    status: Literal[
        "running",
        "complete",
        "accepted",
        "plateau",
        "max_rounds_reached",
        "failed",
    ] = "running"

    def log(
        self,
        node: str,
        decision: str,
        reason: str,
        *,
        supported_count: Optional[int] = None,
        unsupported_count: Optional[int] = None,
        contradicted_count: Optional[int] = None,
        editor_score: Optional[float] = None,
        score_improvement: Optional[float] = None,
        detail: Optional[str] = None,
    ) -> None:
        """Append a history entry. Keyword args are optional for backward compatibility."""
        self.history.append(
            HistoryEvent(
                round=self.round,
                node=node,
                decision=decision,
                reason=reason,
                supported_count=supported_count,
                unsupported_count=unsupported_count,
                contradicted_count=contradicted_count,
                editor_score=editor_score,
                score_improvement=score_improvement,
                detail=detail,
            )
        )

    def next_source_id(self) -> str:
        return f"S{len(self.sources) + 1}"