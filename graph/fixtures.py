"""Frozen per-topic evidence fixtures.

Source.full_text is excluded from Pydantic dumps so it never reaches run JSONL.
Fixture serialisation therefore injects it explicitly; loading restores it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, Field

from graph.config import FIXTURE_FORMAT_VERSION, FIXTURE_SLUG_MAX_CHARS
from graph.state import Source

_SLUG_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


class FixtureMetadata(BaseModel):
    """Provenance and original research cost of a fixture."""

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    provider: str = "unknown"
    model: str = "unknown"
    tavily_include_raw_content: bool = True
    tavily_max_results: int = 5
    raw_page_chars_cap: int = 0
    fixture_format_version: int = FIXTURE_FORMAT_VERSION
    research_prompt_tokens: int | None = None
    research_completion_tokens: int | None = None
    research_total_tokens: int | None = None
    research_latency_seconds: float = 0.0


class TopicFixture(BaseModel):
    """Frozen research output for one topic, reusable across every config."""

    topic: str
    queries: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    research_brief: str = ""
    metadata: FixtureMetadata = Field(default_factory=FixtureMetadata)


def slugify(topic: str) -> str:
    """Filesystem-safe, deterministic slug for a topic."""
    slug = _SLUG_STRIP_RE.sub("-", topic.lower()).strip("-")
    return slug[:FIXTURE_SLUG_MAX_CHARS].rstrip("-") or "topic"


def fixture_path_for(directory: str | Path, topic: str) -> Path:
    """Return the fixture path for a topic inside a directory."""
    return Path(directory) / f"{slugify(topic)}.json"


def fixture_to_dict(fixture: TopicFixture) -> dict[str, Any]:
    """Serialise a fixture, explicitly restoring each source's full_text."""
    payload = fixture.model_dump(mode="json")
    payload["sources"] = [
        {**source.model_dump(mode="json"), "full_text": source.full_text}
        for source in fixture.sources
    ]
    return payload


def fixture_from_dict(payload: dict[str, Any]) -> TopicFixture:
    """Deserialise a fixture, validating sources with their full_text."""
    data = dict(payload)
    data["sources"] = [Source.model_validate(item) for item in payload.get("sources", [])]
    return TopicFixture.model_validate(data)


def save_fixture(path: str | Path, fixture: TopicFixture) -> Path:
    """Write a fixture to disk, creating parent directories."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(fixture_to_dict(fixture), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def load_fixture(path: str | Path) -> TopicFixture:
    """Read a fixture from disk.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the fixture format version is unsupported.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fixture = fixture_from_dict(payload)

    version = fixture.metadata.fixture_format_version
    if version != FIXTURE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported fixture format version {version}; expected {FIXTURE_FORMAT_VERSION}."
        )
    return fixture