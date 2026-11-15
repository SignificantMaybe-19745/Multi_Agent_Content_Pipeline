from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import invoke_llm_with_fallback, invoke_structured_with_fallback
from agents.search import search_web
from graph.state import Source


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
) -> list[Source]:
    seen_urls: set[str] = set()
    sources: list[Source] = []

    for query in queries:
        search_result = search_web(
            query=query,
            max_results=5,
            use_cache=True,
        )

        for item in search_result.get("results", []):
            url = str(item.get("url", "")).strip()

            if not url:
                continue

            if not url.startswith(("http://", "https://")):
                continue

            if url in seen_urls:
                continue

            title = str(item.get("title", "")).strip() or url
            content = str(item.get("content", "")).strip()

            excerpt = content.replace("\n", " ").strip()

            if len(excerpt) > 1200:
                excerpt = excerpt[:1197] + "..."

            source = Source(
                id=f"S{len(sources) + 1}",
                url=url,
                title=title,
                excerpt=excerpt,
            )

            sources.append(source)
            seen_urls.add(url)

            if len(sources) >= max_sources:
                return sources

    return sources


def generate_research_brief(
    topic: str,
    sources: list[Source],
    provider: str | None = None,
) -> str:
    source_blocks = []

    for source in sources:
        excerpt = source.excerpt[:800]

        block = f"""[{source.id}] {source.title}
URL: {source.url}
Excerpt: {excerpt}
"""
        source_blocks.append(block)

    sources_text = "\n\n".join(source_blocks)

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
) -> ResearchOutput:
    queries = generate_search_queries(
        topic=topic,
        provider=provider,
        max_queries=max_queries,
    )

    sources = collect_sources(
        queries=queries,
        max_sources=max_sources,
    )

    if len(sources) < 3:
        raise RuntimeError(
            f"Only found {len(sources)} sources for topic: {topic}. Need at least 3."
        )

    research_brief = generate_research_brief(
        topic=topic,
        sources=sources,
        provider=provider,
    )

    return ResearchOutput(
        topic=topic,
        queries=queries,
        sources=sources,
        research_brief=research_brief,
    )