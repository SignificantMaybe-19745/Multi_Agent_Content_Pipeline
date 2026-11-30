from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import invoke_llm_with_fallback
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
11. Write citations as separate brackets like [S1][S2], never [S1,S2].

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
11. Write citations as separate brackets like [S1][S2], never [S1,S2].

If the sources do not support a claim, DO NOT make it.
"""

_CITATION_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]")
_SOURCE_ID = re.compile(r"S\d+")
# Split on sentence-ending punctuation, but not when a citation like "[S1]" follows.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?!\[\s*S\d)")


def _build_source_reference(sources: list[Source]) -> str:
    lines = []
    for s in sources:
        excerpt = s.excerpt[:600].replace("\n", " ").strip()
        lines.append(f"[{s.id}] {s.title}\nURL: {s.url}\nExcerpt: {excerpt}")
    return "\n\n".join(lines)


def _extract_cited_ids(draft: str) -> list[str]:
    """Return unique source IDs in order of first appearance.

    Handles [S1], [S1][S2], [S1,S2] and [S1, S2].
    """
    seen: set[str] = set()
    result: list[str] = []
    for group in _CITATION_GROUP.findall(draft):
        for sid in _SOURCE_ID.findall(group):
            if sid not in seen:
                seen.add(sid)
                result.append(sid)
    return result


def _validate_citations(draft: str, valid_ids: set[str]) -> list[str]:
    cited = _extract_cited_ids(draft)
    return [c for c in cited if c not in valid_ids]


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            sentences.extend(p.strip() for p in _SENTENCE_SPLIT.split(line) if p.strip())
    return sentences


def find_uncited_sentences(draft: str, min_words: int = 6) -> list[str]:
    """Return sentences that look like factual claims but carry no [S#] citation.

    Zero-token guard against invented examples. Heuristic: questions, short
    fragments, headings, table rows and "Takeaway" lines are ignored.
    """
    flagged: list[str] = []
    for sentence in _split_sentences(draft):
        if len(sentence.split()) < min_words:
            continue
        if sentence.endswith("?"):
            continue
        stripped = sentence.lstrip()
        if stripped.startswith("#") or stripped.startswith("|"):
            continue
        if stripped.lstrip("*_#> ").lower().startswith("takeaway"):
            continue
        if _CITATION_GROUP.search(sentence):
            continue
        flagged.append(sentence)
    return flagged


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

    if len(cited_ids) == 0:
        raise RuntimeError("Writer produced a draft with ZERO citations. This violates the hard rule.")

    return WriterOutput(
        topic=writer_input.topic,
        platform=platform,
        draft=draft,
        source_ids_used=cited_ids,
    )


class FlaggedClaim(BaseModel):
    """One problem the writer must fix during revision."""

    claim_id: str
    text: str
    verdict: Literal["CONTRADICTED", "UNSUPPORTED", "UNCITED"]
    reason: str = ""
    source_ids: list[str] = Field(default_factory=list)


REVISION_SYSTEM_PROMPT = """You are a meticulous writer fixing a post that failed fact-checking.

You receive the CURRENT DRAFT, FLAGGED CLAIMS and EDITOR NOTES. Revise the draft.

STRICT RULES:
1. Fix ONLY what is flagged. Keep every unflagged sentence exactly as written, with its citations.
2. For each flagged claim, do exactly one of:
   a) rewrite it so it says only what the cited source excerpt says, with correct [S#] tags; or
   b) delete the sentence.
3. NEVER add new facts, statistics, examples, anecdotes, quotes or URLs. Everything must come
   from the provided source excerpts. If no source supports an example, omit it.
4. Do NOT broaden a claim ("most", "all", "only", "always") unless the source says so.
5. Cite only the exact IDs provided. Write citations as separate brackets: [S1][S2], never [S1,S2].
6. Apply editor notes about structure, clarity or tone ONLY where they need no new facts.
   Ignore any note that would require facts or examples not in the sources.
7. Output ONLY the revised post. No commentary and no change log."""


def _sources_for_revision(
    sources: list[Source], flagged: list[FlaggedClaim]
) -> list[Source]:
    """Limit excerpts to sources the flagged claims cite (fewer tokens, less room to invent).

    Falls back to all sources when any flagged claim has no citation.
    """
    if not flagged or any(not f.source_ids for f in flagged):
        return sources
    wanted = {sid for f in flagged for sid in f.source_ids}
    subset = [s for s in sources if s.id in wanted]
    return subset or sources


def build_revision_messages(
    *,
    topic: str,
    platform: str,
    current_draft: str,
    sources: list[Source],
    flagged_claims: list[FlaggedClaim],
    editor_notes: list[str],
) -> list[BaseMessage]:
    """Build the messages for a surgical revision. Pure: no LLM call, no I/O."""
    platform = platform.lower().strip()
    if platform not in {"linkedin", "medium"}:
        raise ValueError(f"Unsupported platform: {platform}. Use 'linkedin' or 'medium'.")

    flagged_block = "\n".join(
        f"- [{f.claim_id}] {f.verdict}: \"{f.text}\""
        f" (cited: {', '.join(f.source_ids) or 'none'})"
        + (f" | why: {f.reason}" if f.reason else "")
        for f in flagged_claims
    ) or "- (none)"
    notes_block = "\n".join(f"- {n}" for n in editor_notes) or "- (none)"
    source_block = _build_source_reference(_sources_for_revision(sources, flagged_claims))
    valid_ids = ", ".join(s.id for s in sources)

    human_prompt = f"""Topic: {topic}
Platform: {platform}

CURRENT DRAFT:
{current_draft}

FLAGGED CLAIMS:
{flagged_block}

EDITOR NOTES:
{notes_block}

SOURCE EXCERPTS (the only allowed evidence):
{source_block}

Valid citation IDs: {valid_ids}

Write the revised post now."""

    return [SystemMessage(content=REVISION_SYSTEM_PROMPT), HumanMessage(content=human_prompt)]