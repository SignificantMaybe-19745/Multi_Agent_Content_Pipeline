from __future__ import annotations

from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.citations import extract_cited_ids
from agents.llm import invoke_llm_with_fallback
from graph.state import Source
from typing import Final
from agents.evidence import EvidenceMode, build_evidence_block
from graph.config import (
    EVIDENCE_JOIN,
    MAX_FLAGGED_CLAIMS_IN_PROMPT,
    PASSAGE_CHARS,
    REVISION_EVIDENCE_TOTAL_CHARS,
    WRITER_EVIDENCE_CHARS_PER_SOURCE,
    WRITER_EVIDENCE_TOTAL_CHARS,
)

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
6. Use AT MOST 5 section headings. Prefer fewer, denser sections over many thin ones.
7. Explain concepts concretely with examples from sources.
8. Maintain analytical depth, not surface-level summary.
9. Cite multiple sources when they reinforce each other.
10. If sources conflict, acknowledge the disagreement explicitly.
11. Write citations as separate brackets like [S1][S2], never [S1,S2].
12. Every content sentence MUST end with a citation like [S1]. Bullets and table
    cells inherit the citation of their section's introductory sentence.

If the sources do not support a claim, DO NOT make it.
"""


def _build_source_reference(
    sources: list[Source],
    query: str = "",
    per_source_chars: int = WRITER_EVIDENCE_CHARS_PER_SOURCE,
    total_chars: int = WRITER_EVIDENCE_TOTAL_CHARS,
    mode: EvidenceMode = "passages",
    passage_chars: int = PASSAGE_CHARS,
) -> str:
    """Render the writer's source block from query-relevant evidence."""
    return build_evidence_block(
        sources=sources,
        query=query,
        per_source_chars=per_source_chars,
        total_chars=total_chars,
        mode=mode,
        target_chars=passage_chars,
    )


def _validate_citations(draft: str, valid_ids: set[str]) -> list[str]:
    cited = extract_cited_ids(draft)
    return [c for c in cited if c not in valid_ids]


def write_draft(
    writer_input: WriterInput,
    provider: str | None = None,
    *,
    evidence_mode: EvidenceMode = "passages",
    passage_chars: int = PASSAGE_CHARS,
    evidence_chars_per_source: int = WRITER_EVIDENCE_CHARS_PER_SOURCE,
    evidence_total_chars: int = WRITER_EVIDENCE_TOTAL_CHARS,
) -> WriterOutput:
    """Write an initial grounded draft from topic-relevant evidence.

    Args:
        writer_input: Topic, platform, brief and sources.
        provider: LLM provider override.
        evidence_mode: "passages" or "excerpt" (legacy A/B).
        passage_chars: Target passage length.
        evidence_chars_per_source: Evidence budget per source.
        evidence_total_chars: Total evidence budget.

    Returns:
        The draft and the source ids it cited.

    Raises:
        ValueError: On an unsupported platform.
        RuntimeError: On invalid or zero citations.
    """
    platform = writer_input.platform.lower().strip()

    if platform == "linkedin":
        system_prompt = LINKEDIN_SYSTEM_PROMPT
    elif platform == "medium":
        system_prompt = MEDIUM_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unsupported platform: {platform}. Use 'linkedin' or 'medium'.")

    source_reference = _build_source_reference(
        sources=writer_input.sources,
        query=writer_input.topic,
        per_source_chars=evidence_chars_per_source,
        total_chars=evidence_total_chars,
        mode=evidence_mode,
        passage_chars=passage_chars,
    )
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

    response, _model_name = invoke_llm_with_fallback(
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

    cited_ids = extract_cited_ids(draft)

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
7. Output ONLY the revised post. No commentary and no change log.
8. Only the listed issues are shown; others may exist. Fix the listed ones and
   leave every other sentence exactly as written.
9. Do NOT make the draft longer. Replace or delete flagged sentences. Do not add
   new sentences, sections, tables, lists or examples. Total word count must not
   increase.
"""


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

def _revision_evidence(
    sources: list[Source],
    flagged: list[FlaggedClaim],
    topic: str,
    per_source_chars: int,
    total_chars: int,
    mode: EvidenceMode,
    passage_chars: int,
) -> str:
    """Build revision evidence, ranking each source by the claims that cite it.

    A source cited by no flagged claim falls back to the topic as its query.
    Budget enforcement is delegated to build_evidence_block per source.
    """
    queries: dict[str, str] = {}
    for claim in flagged:
        for source_id in claim.source_ids:
            existing = queries.get(source_id, "")
            queries[source_id] = f"{existing} {claim.text}".strip()

    blocks: list[str] = []
    used = 0

    for source in sources:
        remaining = total_chars - used
        if remaining <= 0:
            break

        block = build_evidence_block(
            sources=[source],
            query=queries.get(source.id, topic),
            per_source_chars=per_source_chars,
            total_chars=remaining,
            mode=mode,
            target_chars=passage_chars,
        )
        if not block:
            continue

        blocks.append(block)
        used += len(block) + len(EVIDENCE_JOIN)

    return EVIDENCE_JOIN.join(blocks)


def build_revision_messages(
    *,
    topic: str,
    platform: str,
    current_draft: str,
    sources: list[Source],
    flagged_claims: list[FlaggedClaim],
    editor_notes: list[str],
    evidence_mode: EvidenceMode = "passages",
    passage_chars: int = PASSAGE_CHARS,
    evidence_chars_per_source: int = WRITER_EVIDENCE_CHARS_PER_SOURCE,
    evidence_total_chars: int = REVISION_EVIDENCE_TOTAL_CHARS,
    max_flagged: int = MAX_FLAGGED_CLAIMS_IN_PROMPT,
    forbid_expansion: bool = True,
) -> list[BaseMessage]:
    """Build messages for a surgical revision. Pure: no LLM call, no I/O.

    Only the first max_flagged claims are shown, to keep the prompt inside the
    provider's token budget. Evidence for each cited source is ranked by the
    text of the claims citing it.

    Args:
        topic: Content topic.
        platform: "linkedin" or "medium".
        current_draft: Draft to revise.
        sources: All available sources.
        flagged_claims: Problems to fix, worst first.
        editor_notes: Editor must_fix and suggestions.
        evidence_mode: "passages" or "excerpt".
        passage_chars: Target passage length.
        evidence_chars_per_source: Evidence budget per source.
        evidence_total_chars: Total evidence budget.
        max_flagged: Maximum flagged claims included in the prompt.

    Returns:
        System and human messages.

    Raises:
        ValueError: On an unsupported platform.
    """
    platform = platform.lower().strip()
    if platform not in {"linkedin", "medium"}:
        raise ValueError(f"Unsupported platform: {platform}. Use 'linkedin' or 'medium'.")

    shown = flagged_claims[:max_flagged]

    flagged_block = "\n".join(
        f"- [{f.claim_id}] {f.verdict}: \"{f.text}\""
        f" (cited: {', '.join(f.source_ids) or 'none'})"
        + (f" | why: {f.reason}" if f.reason else "")
        for f in shown
    ) or "- (none)"
    notes_block = "\n".join(f"- {n}" for n in editor_notes) or "- (none)"

    revision_sources = _sources_for_revision(sources, shown)
    source_block = _revision_evidence(
        sources=revision_sources,
        flagged=shown,
        topic=topic,
        per_source_chars=evidence_chars_per_source,
        total_chars=evidence_total_chars,
        mode=evidence_mode,
        passage_chars=passage_chars,
    )
    valid_ids = ", ".join(s.id for s in sources)

    human_prompt = f"""Topic: {topic}
Platform: {platform}

CURRENT DRAFT:
{current_draft}

FLAGGED CLAIMS:
{flagged_block}

EDITOR NOTES:
{notes_block}

SOURCE EVIDENCE (the only allowed evidence):
{source_block}

Valid citation IDs: {valid_ids}

Write the revised post now."""

    system_prompt = REVISION_SYSTEM_PROMPT
    if not forbid_expansion:
        system_prompt = system_prompt.replace(
            "9. Do NOT make the draft longer. Replace or delete flagged sentences. Do not add\n"
            "   new sentences, sections, tables, lists or examples. Total word count must not\n"
            "   increase.",
            "9. Improve the draft where the notes ask for it.",
        )

    return [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]