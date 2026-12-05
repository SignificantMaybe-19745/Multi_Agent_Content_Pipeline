"""Source model tests: full_text stays in memory, never in dumps."""

from __future__ import annotations

from graph.state import PipelineState, Source

SECRET = "FULL PAGE TEXT THAT MUST NOT LEAK"


def test_full_text_present_in_memory() -> None:
    source = Source(id="S1", url="https://x.test", title="t", excerpt="e", full_text=SECRET)
    assert source.full_text == SECRET


def test_full_text_absent_from_dumps() -> None:
    source = Source(id="S1", url="https://x.test", title="t", excerpt="e", full_text=SECRET)
    assert "full_text" not in source.model_dump()
    assert SECRET not in source.model_dump_json()


def test_full_text_absent_from_state_dumps() -> None:
    state = PipelineState(topic="t")
    state.sources.append(
        Source(id="S1", url="https://x.test", title="t", excerpt="e", full_text=SECRET)
    )
    assert SECRET not in state.model_dump_json()


def test_full_text_defaults_to_empty() -> None:
    assert Source(id="S1", url="u", title="t", excerpt="e").full_text == ""