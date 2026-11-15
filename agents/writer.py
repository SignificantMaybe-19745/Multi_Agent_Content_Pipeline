from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import invoke_llm_with_fallback
from agents.researcher import ResearchOutput
from graph.state import Source


class WriterInput(BaseModel):
    topic: str
    platform: str
    research_brief: str
    sources: list[Source]


class WriterOutput(BaseModel):
    topic: str
    platform: str
    draft: str
    source_ids_used: list[str]


LINKEDIN_SYSTEM_PROMPT = """You are an elite LinkedIn ghostwriter for technical leaders.

Write an information-dense post using ONLY the provided sources.

STRICT RULES:
1. You may ONLY cite sources using their exact IDs: [S1], [S2], etc.
2. NEVER invent source IDs. NEVER use IDs not in the provided list.
3. NEVER invent facts, statistics, quotes, or URLs.
4. EVERY factual statement MUST include at least one source citation.
5. No motivational fluff. No generic advice. No "in today's world" filler.
6. Short paragraphs (1-3 sentences max).
7. Strong hook in first line.
8. Concrete examples, numbers, or specific claims only.
9. Professional but sharp tone. Not corporate-speak.
10. End with a concise takeaway or question.

If the sources do not support a claim, DO NOT make it.
"""

MEDIUM_SYSTEM_PROMPT = """You are a senior technical writer for Medium.

Write a thorough, well-structured article using ONLY the provided sources.

STRICT RULES:
1. You may ONLY cite sources using their exact IDs: [S1], [S2], etc.
2. NEVER invent source IDs. NEVER use IDs not in the provided list.
3. NEVER invent facts, statistics, quotes, or URLs.
4. EVERY factual statement MUST include at least one source citation.
5. No filler. No vague generalizations.
6. Use clear section structure with headers if appropriate.
7. Explain concepts concretely with examples from sources.
8. Maintain analytical depth, not surface-level summary.
9. Cite multiple sources when they reinforce each other.
10. If sources conflict, acknowledge the disagreement explicitly.

If the sources do not support a claim, DO NOT make it.
"""


def _build_source_reference(sources: list[Source]) -> str:
    lines = []
    for s in sources:
        excerpt = s.excerpt[:600].replace("\n", " ").strip()
        lines.append(f"[{s.id}] {s.title}\nURL: {s.url}\nExcerpt: {excerpt}")
    return "\n\n".join(lines)


def _extract_cited_ids(draft: str) -> list[str]:
    matches = re.findall(r"\[S(\d+)\]", draft)
    seen = set()
    result = []
    for m in matches:
        sid = f"S{m}"
        if sid not in seen:
            seen.add(sid)
            result.append(sid)
    return result


def _validate_citations(draft: str, valid_ids: set[str]) -> list[str]:
    cited = _extract_cited_ids(draft)
    invalid = [c for c in cited if c not in valid_ids]
    return invalid


def write_draft(
    writer_input: WriterInput,
    provider: str | None = None,
) -> WriterOutput:
    platform = writer_input.platform.lower().strip()

    if platform == "linkedin":
        system_prompt = LINKEDIN_SYSTEM_PROMPT
    elif platform == "medium":
        system_prompt = MEDIUM_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unsupported platform: {platform}. Use 'linkedin' or 'medium'.")

    source_reference = _build_source_reference(writer_input.sources)
    valid_ids = {s.id for s in writer_input.sources}

    human_prompt = f"""Topic: {writer_input.topic}
Platform: {platform}

Research Brief:
{writer_input.research_brief}

Available Sources (you may ONLY cite these IDs):
{source_reference}

Write the draft now. Remember: every factual statement needs a citation like [S1].
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response, model_name = invoke_llm_with_fallback(
        messages=messages,
        provider=provider,
        temperature=0.3,
        run_name=f"writer.draft.{platform}",
    )

    content = response.content if isinstance(response.content, str) else str(response.content)
    draft = content.strip()

    invalid_citations = _validate_citations(draft, valid_ids)
    if invalid_citations:
        raise RuntimeError(
            f"Writer produced invalid source IDs: {invalid_citations}. "
            f"Valid IDs: {sorted(valid_ids)}"
        )

    cited_ids = _extract_cited_ids(draft)
    uncited_sources = valid_ids - set(cited_ids)

    # Warning, not failure. Some sources may legitimately not be used.
    if len(cited_ids) == 0:
        raise RuntimeError("Writer produced a draft with ZERO citations. This violates the hard rule.")

    return WriterOutput(
        topic=writer_input.topic,
        platform=platform,
        draft=draft,
        source_ids_used=cited_ids,
    )