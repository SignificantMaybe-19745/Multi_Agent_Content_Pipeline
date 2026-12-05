from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import invoke_llm_with_fallback, invoke_structured_with_fallback
from agents.search import search_web
from graph.state import Source

from agents.evidence import build_evidence_block, is_near_duplicate, make_excerpt
from graph.config import (
    BRIEF_EVIDENCE_CHARS_PER_SOURCE,
    BRIEF_EVIDENCE_TOTAL_CHARS,
    PASSAGE_CHARS,
    RAW_PAGE_CHARS_CAP,
    SOURCE_EXCERPT_CHARS,
    USE_TRAFILATURA_FALLBACK,
)


class QueryPlan(BaseModel):
    queries: list[str] = Field(default_factory=list)


class ResearchOutput(BaseModel):
    topic: str
    queries: list[str]
    sources: list[Source]
    research_brief: str


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(str(item) for item in content)

    return str(content)


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_query_plan(text: str) -> QueryPlan:
    text = _strip_code_fences(text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match_dict = re.search(r"\{.*\}", text, re.DOTALL)
        match_list = re.search(r"\[.*\]", text, re.DOTALL)

        if match_dict:
            data = json.loads(match_dict.group(0))
        elif match_list:
            data = json.loads(match_list.group(0))
        else:
            raise ValueError("Could not parse query JSON from model output.")

    if isinstance(data, list):
        data = {"queries": data}

    if not isinstance(data, dict):
        raise ValueError("Query plan JSON must be an object or list of strings.")

    queries = data.get("queries", [])

    if isinstance(queries, str):
        queries = [queries]

    cleaned = [str(q).strip() for q in queries if str(q).strip()]

    return QueryPlan(queries=cleaned)


def generate_search_queries(
    topic: str,
    provider: str | None = None,
    max_queries: int = 5,
) -> list[str]:
    system_prompt = """You are a research planner.

Your job is to generate high-quality web search queries for a research agent.

Rules:
- Output ONLY valid JSON.
- Do not wrap the JSON in markdown.
- Do not add commentary.
- Generate 3 to 5 distinct search queries.
- Queries should be specific and likely to return useful factual sources.
"""

    human_prompt = f"""Topic: {topic}

Return JSON in exactly this format:

{{
  "queries": [
    "first search query",
    "second search query",
    "third search query"
  ]
}}
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    try:
        plan, _model_name = invoke_structured_with_fallback(
            schema=QueryPlan,
            messages=messages,
            provider=provider,
            temperature=0.0,
            run_name="researcher.generate_queries",
        )

    except Exception:
        # Fallback to plain JSON generation if structured output fails.
        response, _model_name = invoke_llm_with_fallback(
            messages=messages,
            provider=provider,
            temperature=0.0,
            run_name="researcher.generate_queries.fallback",
        )

        plan = _parse_query_plan(_as_text(response.content))

    cleaned: list[str] = []

    for query in plan.queries:
        q = str(query).strip().strip('"').strip("'")

        if not q:
            continue

        if q.lower() in [existing.lower() for existing in cleaned]:
            continue

        cleaned.append(q)

    if not cleaned:
        cleaned = [topic]

    # Make sure we have at least 3 queries.
    backup_queries = [
        topic,
        f"{topic} overview",
        f"{topic} statistics",
        f"{topic} examples",
        f"{topic} recent developments",
    ]

    for backup in backup_queries:
        if len(cleaned) >= 3:
            break

        if backup.lower() not in [existing.lower() for existing in cleaned]:
            cleaned.append(backup)

    return cleaned[:max_queries]


def collect_sources(
    queries: list[str],
    max_sources: int = 10,
    *,
    raw_page_chars_cap: int = RAW_PAGE_CHARS_CAP,
    use_trafilatura_fallback: bool = USE_TRAFILATURA_FALLBACK,
    excerpt_chars: int = SOURCE_EXCERPT_CHARS,
) -> list[Source]:
    """Collect deduplicated sources with full page text and a short excerpt.

    Deduplicates by URL and by near-duplicate page text. The excerpt is cut at a
    sentence boundary with no ellipsis; full_text carries the cleaned page text
    for evidence selection.

    Args:
        queries: Search queries to run in order.
        max_sources: Hard cap on returned sources.
        raw_page_chars_cap: Maximum stored page text per source.
        use_trafilatura_fallback: Enable optional page-fetch fallback.
        excerpt_chars: Maximum excerpt length.

    Returns:
        Sources with stable ids S1..Sn in collection order.
    """
    seen_urls: set[str] = set()
    kept_texts: list[str] = []
    sources: list[Source] = []

    for query in queries:
        search_result = search_web(
            query=query,
            max_results=5,
            use_cache=True,
            raw_chars_cap=raw_page_chars_cap,
            use_trafilatura=use_trafilatura_fallback,
        )

        for item in search_result.get("results", []):
            url = str(item.get("url", "")).strip()
            if not url or not url.startswith(("http://", "https://")):
                continue
            if url in seen_urls:
                continue

            content = str(item.get("content", "") or "").strip()
            full_text = str(item.get("raw_content", "") or "").strip()

            if any(is_near_duplicate(full_text, kept) for kept in kept_texts):
                seen_urls.add(url)
                continue

            title = str(item.get("title", "") or "").strip() or url
            excerpt = make_excerpt(full_text or content, excerpt_chars)

            sources.append(
                Source(
                    id=f"S{len(sources) + 1}",
                    url=url,
                    title=title,
                    excerpt=excerpt,
                    full_text=full_text,
                )
            )
            seen_urls.add(url)
            kept_texts.append(full_text)

            if len(sources) >= max_sources:
                return sources

    return sources

def generate_research_brief(
    topic: str,
    sources: list[Source],
    provider: str | None = None,
    *,
    evidence_mode: str = "passages",
    passage_chars: int = PASSAGE_CHARS,
    evidence_chars_per_source: int = BRIEF_EVIDENCE_CHARS_PER_SOURCE,
    evidence_total_chars: int = BRIEF_EVIDENCE_TOTAL_CHARS,
) -> str:
    """Write a grounded research brief from topic-relevant passages.

    Args:
        topic: Research topic; also the evidence ranking query.
        sources: Collected sources.
        provider: LLM provider override.
        evidence_mode: "passages" or "excerpt".
        passage_chars: Target passage length.
        evidence_chars_per_source: Evidence budget per source.
        evidence_total_chars: Total evidence budget.

    Returns:
        The research brief text.

    Raises:
        RuntimeError: If the model returns an unusably short brief.
    """
    sources_text = build_evidence_block(
        sources=sources,
        query=topic,
        per_source_chars=evidence_chars_per_source,
        total_chars=evidence_total_chars,
        mode=evidence_mode,
        target_chars=passage_chars,
    )

    system_prompt = """You are a rigorous research analyst.

Write a research brief using ONLY the provided sources.

Rules:
- Do not invent facts.
- Do not invent numbers.
- Do not invent quotes.
- Do not use outside knowledge.
- Cite source IDs like [S1], [S2], [S3].
- Every factual statement must have at least one source citation.
- If sources conflict, explicitly mention the conflict.
- Write 150 to 250 words.
- Use clear, dense prose.
"""

    human_prompt = f"""Topic: {topic}

Sources:

{sources_text}

Write the research brief now.
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response, _model_name = invoke_llm_with_fallback(
        messages=messages,
        provider=provider,
        temperature=0.0,
        run_name="researcher.generate_brief",
    )

    brief = _as_text(response.content).strip()

    if len(brief) < 50:
        raise RuntimeError("Research brief was too short. Something went wrong.")

    return brief


def run_research(
    topic: str,
    provider: str | None = None,
    max_queries: int = 5,
    max_sources: int = 10,
    *,
    evidence_mode: str = "passages",
    passage_chars: int = PASSAGE_CHARS,
    brief_evidence_chars_per_source: int = BRIEF_EVIDENCE_CHARS_PER_SOURCE,
    brief_evidence_total_chars: int = BRIEF_EVIDENCE_TOTAL_CHARS,
    raw_page_chars_cap: int = RAW_PAGE_CHARS_CAP,
    use_trafilatura_fallback: bool = USE_TRAFILATURA_FALLBACK,
) -> ResearchOutput:
    """Run query generation, source collection and brief writing.

    All evidence budgets are keyword-only with defaults, so existing callers
    keep working unchanged.
    """
    queries = generate_search_queries(
        topic=topic,
        provider=provider,
        max_queries=max_queries,
    )

    sources = collect_sources(
        queries=queries,
        max_sources=max_sources,
        raw_page_chars_cap=raw_page_chars_cap,
        use_trafilatura_fallback=use_trafilatura_fallback,
    )

    if len(sources) < 3:
        raise RuntimeError(
            f"Only found {len(sources)} sources for topic: {topic}. Need at least 3."
        )

    research_brief = generate_research_brief(
        topic=topic,
        sources=sources,
        provider=provider,
        evidence_mode=evidence_mode,
        passage_chars=passage_chars,
        evidence_chars_per_source=brief_evidence_chars_per_source,
        evidence_total_chars=brief_evidence_total_chars,
    )

    return ResearchOutput(
        topic=topic,
        queries=queries,
        sources=sources,
        research_brief=research_brief,
    )