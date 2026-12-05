"""Evidence config defaults and bounds."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from graph.config import PRESETS, PipelineConfig


def test_defaults() -> None:
    config = PipelineConfig()
    assert config.evidence_mode == "passages"
    assert config.use_trafilatura_fallback is False
    assert config.max_prompt_chars == 18_000
    assert config.writer_evidence_total_chars <= config.max_prompt_chars
    assert config.revision_evidence_total_chars < config.writer_evidence_total_chars


def test_excerpt_mode_accepted() -> None:
    assert PipelineConfig(evidence_mode="excerpt").evidence_mode == "excerpt"


def test_invalid_mode_rejected() -> None:
    with pytest.raises(ValidationError):
        PipelineConfig(evidence_mode="nonsense")


def test_bounds_enforced() -> None:
    with pytest.raises(ValidationError):
        PipelineConfig(passage_chars=50)
    with pytest.raises(ValidationError):
        PipelineConfig(max_prompt_chars=100)


def test_presets_unchanged() -> None:
    assert set(PRESETS) == {"B", "C", "D", "E", "F"}
    assert PRESETS["D"].max_rounds == 1
    assert PRESETS["F"].max_rounds == 3