from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Platform(str, Enum):
    linkedin = "linkedin"
    medium = "medium"


class Source(BaseModel):
    id: str = Field(description="Stable source id like S1, S2, S3")
    url: str
    title: str
    excerpt: str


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


class PipelineState(BaseModel):
    topic: str
    platform: Platform = Platform.linkedin

    sources: list[Source] = Field(default_factory=list)
    research_brief: Optional[str] = None

    draft: Optional[str] = None
    claims: list[Claim] = Field(default_factory=list)
    editor_feedback: Optional[EditorFeedback] = None

    round: int = 0
    max_rounds: int = 3

    history: list[HistoryEvent] = Field(default_factory=list)
    status: Literal["running", "complete", "failed"] = "running"

    def log(self, node: str, decision: str, reason: str) -> None:
        self.history.append(
            HistoryEvent(
                round=self.round,
                node=node,
                decision=decision,
                reason=reason,
            )
        )

    def next_source_id(self) -> str:
        return f"S{len(self.sources) + 1}"