from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from graph.config import SEARCH_CACHE_SCHEMA

DB_PATH = Path(os.getenv("SQLITE_PATH", "data/cache/search.sqlite3"))


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS search_cache (
                cache_key TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                max_results INTEGER NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def cache_key(
    query: str,
    max_results: int,
    *,
    include_raw_content: bool = False,
    schema_version: int = SEARCH_CACHE_SCHEMA,
) -> str:
    """Build the search cache key.

    The raw-content setting and a schema version are part of the key, so entries
    written before raw content existed can never be served to a caller that
    expects it.

    Args:
        query: Search query text.
        max_results: Requested result count.
        include_raw_content: Whether raw page text was requested.
        schema_version: Cache layout version; bump to invalidate old entries.

    Returns:
        A hex digest usable as the primary key.
    """
    normalized = " ".join(query.lower().split())
    payload = f"v{schema_version}:{normalized}:{max_results}:raw={int(include_raw_content)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_search(cache_key: str, ttl_hours: int = 168):
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT response_json, created_at FROM search_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

        if row is None:
            return None

        created_at = datetime.fromisoformat(row["created_at"])

        if utcnow() - created_at > timedelta(hours=ttl_hours):
            return None

        return json.loads(row["response_json"])
    finally:
        conn.close()


def set_cached_search(
    cache_key: str,
    query: str,
    max_results: int,
    response: dict,
) -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO search_cache (
                cache_key,
                query,
                max_results,
                response_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                query = excluded.query,
                max_results = excluded.max_results,
                response_json = excluded.response_json,
                created_at = excluded.created_at
            """,
            (
                cache_key,
                query,
                max_results,
                json.dumps(response, ensure_ascii=False),
                utcnow().isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()