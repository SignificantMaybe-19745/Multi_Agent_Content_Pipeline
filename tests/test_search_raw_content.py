"""Search-layer cache and raw-content tests. No network."""

from __future__ import annotations

import pytest

import agents.search as search
from agents.db import cache_key

LONG_PAGE = "Vector databases index embeddings for fast retrieval. " * 100


class FakeClient:
    """Records calls and returns a fixed Tavily-shaped payload."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "results": [
                {
                    "title": "T",
                    "url": "https://example.test/a",
                    "content": "short snippet",
                    "raw_content": LONG_PAGE,
                    "score": 0.9,
                }
            ]
        }


@pytest.fixture
def wired(monkeypatch):
    """Disable sleeps and DB writes; return the fake client and stored payload."""
    monkeypatch.setenv("TAVILY_SLEEP_SECONDS", "0")
    monkeypatch.setattr(search, "init_db", lambda: None)
    stored: dict = {}
    monkeypatch.setattr(search, "set_cached_search", lambda **kw: stored.update(kw))
    client = FakeClient()
    monkeypatch.setattr(search, "get_tavily_client", lambda: client)
    return client, stored


def test_cache_key_includes_raw_setting() -> None:
    without = cache_key("q", 5, include_raw_content=False)
    with_raw = cache_key("q", 5, include_raw_content=True)
    assert without != with_raw


def test_cache_key_changes_with_schema_version() -> None:
    assert cache_key("q", 5, schema_version=1) != cache_key("q", 5, schema_version=2)


def test_requests_raw_content_and_stores_it(wired, monkeypatch) -> None:
    client, stored = wired
    monkeypatch.setattr(search, "get_cached_search", lambda *a, **k: None)

    payload = search.search_web("q", max_results=1)

    assert client.calls[0]["include_raw_content"] is True
    assert len(payload["results"][0]["raw_content"]) > 1000
    assert len(stored["response"]["results"][0]["raw_content"]) > 1000


def test_legacy_cache_entry_without_raw_is_refetched(wired, monkeypatch) -> None:
    client, _ = wired
    legacy = {
        "query": "q",
        "results": [{"title": "T", "url": "https://example.test/a", "content": "c", "score": 1.0}],
    }
    monkeypatch.setattr(search, "get_cached_search", lambda *a, **k: legacy)

    payload = search.search_web("q", max_results=1)

    assert client.calls, "legacy entry must not be served"
    assert "raw_content" in payload["results"][0]


def test_cache_hit_with_raw_content_skips_api(wired, monkeypatch) -> None:
    client, _ = wired
    cached = {
        "query": "q",
        "results": [
            {
                "title": "T",
                "url": "https://example.test/a",
                "content": "c",
                "score": 1.0,
                "raw_content": LONG_PAGE,
            }
        ],
    }
    monkeypatch.setattr(search, "get_cached_search", lambda *a, **k: cached)

    payload = search.search_web("q", max_results=1)

    assert client.calls == []
    assert payload["results"][0]["raw_content"] == LONG_PAGE


def test_short_raw_content_falls_back_to_snippet(monkeypatch) -> None:
    monkeypatch.setenv("TAVILY_SLEEP_SECONDS", "0")
    monkeypatch.setattr(search, "init_db", lambda: None)
    monkeypatch.setattr(search, "get_cached_search", lambda *a, **k: None)
    monkeypatch.setattr(search, "set_cached_search", lambda **kw: None)

    class ShortClient:
        def search(self, **kwargs):
            return {
                "results": [
                    {
                        "title": "T",
                        "url": "https://example.test/a",
                        "content": "usable snippet text",
                        "raw_content": "tiny",
                        "score": 1.0,
                    }
                ]
            }

    monkeypatch.setattr(search, "get_tavily_client", lambda: ShortClient())

    payload = search.search_web("q", max_results=1)
    assert payload["results"][0]["raw_content"] == "usable snippet text"