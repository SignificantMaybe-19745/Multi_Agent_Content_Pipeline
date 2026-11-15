from __future__ import annotations

import os
import time

from tavily import TavilyClient

from agents.db import cache_key, get_cached_search, init_db, set_cached_search
from agents.llm import require_env


def get_tavily_client() -> TavilyClient:
    return TavilyClient(api_key=require_env("TAVILY_API_KEY"))


def _to_dict(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return obj


def search_web(
    query: str,
    max_results: int = 5,
    use_cache: bool = True,
    ttl_hours: int = 168,
) -> dict:
    """
    Runs a Tavily search and caches results in SQLite.

    Returns:
        {
            "query": "...",
            "results": [
                {
                    "title": "...",
                    "url": "...",
                    "content": "...",
                    "score": ...
                }
            ]
        }
    """
    init_db()

    key = cache_key(query=query, max_results=max_results)

    if use_cache:
        cached = get_cached_search(key, ttl_hours=ttl_hours)
        if cached is not None:
            return cached

    client = get_tavily_client()

    raw = client.search(
        query=query,
        max_results=max_results,
    )

    # Small sleep to be polite to free-tier rate limits.
    sleep_seconds = float(os.getenv("TAVILY_SLEEP_SECONDS", "0.25"))
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    raw = _to_dict(raw)

    if not isinstance(raw, dict):
        raw = {"results": []}

    raw_results = raw.get("results", [])
    results = []

    for item in raw_results:
        item = _to_dict(item)

        if not isinstance(item, dict):
            continue

        url = str(item.get("url", "")).strip()
        if not url:
            continue

        results.append(
            {
                "title": str(item.get("title", "")).strip(),
                "url": url,
                "content": str(item.get("content", "")).strip(),
                "score": item.get("score"),
            }
        )

    payload = {
        "query": query,
        "results": results,
    }

    set_cached_search(
        cache_key=key,
        query=query,
        max_results=max_results,
        response=payload,
    )

    return payload