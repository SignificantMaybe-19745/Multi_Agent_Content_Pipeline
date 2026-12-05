from __future__ import annotations

import logging
import os
import time

from tavily import TavilyClient

from agents.db import cache_key, get_cached_search, init_db, set_cached_search
from agents.evidence import clean_page_text
from agents.llm import require_env
from graph.config import (
    MIN_RAW_CONTENT_CHARS,
    RAW_PAGE_CHARS_CAP,
    USE_TRAFILATURA_FALLBACK,
)

logger = logging.getLogger(__name__)


def get_tavily_client() -> TavilyClient:
    return TavilyClient(api_key=require_env("TAVILY_API_KEY"))


def _to_dict(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return obj

def _fetch_page_text(url: str) -> str:
    """Optional trafilatura fallback for pages with no raw content.

    Off by default. Returns "" on missing dependency or any failure, so a
    misconfigured optional path can never break a search.
    """
    try:
        import trafilatura
    except ImportError:
        logger.warning("trafilatura not installed; skipping fallback for %s", url)
        return ""

    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return ""
        return trafilatura.extract(downloaded) or ""
    except Exception as exc:
        logger.warning("trafilatura fallback failed for %s: %s", url, exc)
        return ""


def _payload_has_raw_content(payload: dict) -> bool:
    """True when every cached result carries the raw_content field."""
    results = payload.get("results", [])
    return all(isinstance(item, dict) and "raw_content" in item for item in results)

def search_web(
    query: str,
    max_results: int = 5,
    use_cache: bool = True,
    ttl_hours: int = 168,
    include_raw_content: bool = True,
    raw_chars_cap: int = RAW_PAGE_CHARS_CAP,
    use_trafilatura: bool = USE_TRAFILATURA_FALLBACK,
) -> dict:
    """Run a Tavily search, returning cleaned full page text per result.

    Each result keeps title, url, content and score, and gains raw_content:
    cleaned page text capped at raw_chars_cap. When raw content is missing or
    shorter than MIN_RAW_CONTENT_CHARS, falls back to the short content snippet
    (optionally via trafilatura first).

    Args:
        query: Search query.
        max_results: Maximum results requested from Tavily.
        use_cache: Read and write the SQLite cache.
        ttl_hours: Cache lifetime.
        include_raw_content: Request full page text from Tavily.
        raw_chars_cap: Maximum stored characters per page.
        use_trafilatura: Enable the optional trafilatura fallback.

    Returns:
        {"query": str, "results": [{title, url, content, score, raw_content}]}
    """
    init_db()

    key = cache_key(query=query, max_results=max_results, include_raw_content=include_raw_content)

    if use_cache:
        cached = get_cached_search(key, ttl_hours=ttl_hours)
        if cached is not None and (not include_raw_content or _payload_has_raw_content(cached)):
            return cached
        if cached is not None:
            logger.info("Ignoring cached entry without raw content for query %r", query)

    client = get_tavily_client()
    raw = client.search(
        query=query,
        max_results=max_results,
        include_raw_content=include_raw_content,
    )

    sleep_seconds = float(os.getenv("TAVILY_SLEEP_SECONDS", "0.25"))
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    raw = _to_dict(raw)
    if not isinstance(raw, dict):
        raw = {"results": []}

    results: list[dict] = []

    for item in raw.get("results", []):
        item = _to_dict(item)
        if not isinstance(item, dict):
            continue

        url = str(item.get("url", "")).strip()
        if not url:
            continue

        content = str(item.get("content", "") or "").strip()
        page_text = clean_page_text(str(item.get("raw_content", "") or ""), raw_chars_cap)

        if len(page_text) < MIN_RAW_CONTENT_CHARS and use_trafilatura:
            page_text = clean_page_text(_fetch_page_text(url), raw_chars_cap)

        if len(page_text) < MIN_RAW_CONTENT_CHARS:
            page_text = clean_page_text(content, raw_chars_cap) or content

        results.append(
            {
                "title": str(item.get("title", "") or "").strip(),
                "url": url,
                "content": content,
                "score": item.get("score"),
                "raw_content": page_text,
            }
        )

    payload = {"query": query, "results": results}

    set_cached_search(
        cache_key=key,
        query=query,
        max_results=max_results,
        response=payload,
    )

    return payload