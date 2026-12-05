from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel

from agents.citations import (
    extract_cited_ids,
    find_uncited_sentences,
    split_sentences,
    strip_citations,
)

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")
HEADING_RE = re.compile(r"^#{1,6}\s", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+", re.MULTILINE)
TABLE_LINE_RE = re.compile(r"^\s*.*\|.*\|.*$", re.MULTILINE)

FLUFF_PHRASES = [
    "in today's fast-paced",
    "in today’s fast-paced",
    "game changer",
    "game-changer",
    "unlock the power",
    "revolutionize",
    "delve",
    "in conclusion",
    "as we all know",
    "it is worth noting",
    "at the end of the day",
    "cutting-edge",
    "next-generation",
    "paradigm shift",
    "mission-critical",
]

TAKEAWAY_MARKERS: Final[tuple[str, ...]] = (
    "takeaway",
    "key lesson",
    "bottom line",
    "conclusion",
    "what to watch",
    "recommendation",
    "final thought",
    "tl;dr",
    "tldr",
    "summary",
    "in short",
)

OVERLONG_PARAGRAPH_WORDS: Final[int] = 70
LINKEDIN_HOOK_WORD_LIMIT: Final[int] = 18
MEDIUM_HOOK_WORD_LIMIT: Final[int] = 45
WORDS_PER_MINUTE: Final[float] = 225.0
SECONDS_PER_MINUTE: Final[int] = 60
TAIL_PARAGRAPHS_FOR_TAKEAWAY: Final[int] = 3


class EditorDiagnostics(BaseModel):
    platform: str
    word_count: int
    char_count: int
    paragraph_count: int
    avg_paragraph_words: float
    max_paragraph_words: int
    overlong_paragraph_count: int
    citation_count: int
    unique_source_ids: list[str]
    uncited_factual_sentences: int
    heading_count: int
    bullet_count: int
    table_line_count: int
    has_hook: bool
    has_takeaway: bool
    fluff_phrase_count: int
    fluff_phrases: list[str]
    estimated_reading_time_seconds: int


def _count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def _source_sort_key(source_id: str) -> int:
    if source_id.startswith("S") and source_id[1:].isdigit():
        return int(source_id[1:])
    return 10**9


def _sort_source_ids(source_ids: set[str]) -> list[str]:
    return sorted(source_ids, key=_source_sort_key)


def _is_prose_paragraph(paragraph: str) -> bool:
    """Headings, table rows and list items are structure, not prose paragraphs."""
    stripped = paragraph.lstrip()
    if stripped.startswith("#") or stripped.startswith("|"):
        return False
    return not BULLET_RE.match(stripped)


def analyze_draft(draft: str, platform: str) -> EditorDiagnostics:
    draft = draft.strip()
    platform = platform.lower().strip()

    if not draft:
        return EditorDiagnostics(
            platform=platform,
            word_count=0,
            char_count=0,
            paragraph_count=0,
            avg_paragraph_words=0.0,
            max_paragraph_words=0,
            overlong_paragraph_count=0,
            citation_count=0,
            unique_source_ids=[],
            uncited_factual_sentences=0,
            heading_count=0,
            bullet_count=0,
            table_line_count=0,
            has_hook=False,
            has_takeaway=False,
            fluff_phrase_count=0,
            fluff_phrases=[],
            estimated_reading_time_seconds=0,
        )

    blocks = [p.strip() for p in re.split(r"\n{2,}", draft) if p.strip()]

    # Paragraph-length rules apply to prose only, so tables and bullet lists
    # are not penalised as "overlong paragraphs".
    prose_blocks = [block for block in blocks if _is_prose_paragraph(block)]
    prose_word_counts = [_count_words(strip_citations(b)) for b in prose_blocks]

    word_count = _count_words(strip_citations(draft))
    char_count = len(draft)
    paragraph_count = len(prose_blocks)

    avg_paragraph_words = (
        round(sum(prose_word_counts) / paragraph_count, 2) if paragraph_count else 0.0
    )
    max_paragraph_words = max(prose_word_counts) if prose_word_counts else 0
    overlong_paragraph_count = sum(
        1 for count in prose_word_counts if count > OVERLONG_PARAGRAPH_WORDS
    )

    cited_ids = extract_cited_ids(draft)
    citation_count = len(cited_ids)
    unique_source_ids = _sort_source_ids(set(cited_ids))
    uncited_factual_sentences = len(find_uncited_sentences(draft))

    heading_count = len(HEADING_RE.findall(draft))
    bullet_count = len(BULLET_RE.findall(draft))
    table_line_count = len(TABLE_LINE_RE.findall(draft))

    first_paragraph = prose_blocks[0] if prose_blocks else ""
    first_paragraph_words = _count_words(strip_citations(first_paragraph))
    hook_word_limit = (
        LINKEDIN_HOOK_WORD_LIMIT if platform == "linkedin" else MEDIUM_HOOK_WORD_LIMIT
    )
    has_hook = 0 < first_paragraph_words <= hook_word_limit

    # Scan the tail blocks AND heading text, so a "## TL;DR" section counts.
    tail_text = " ".join(blocks[-TAIL_PARAGRAPHS_FOR_TAKEAWAY:]).lower()
    has_takeaway = "?" in tail_text or any(
        marker in tail_text for marker in TAKEAWAY_MARKERS
    )

    lower_draft = draft.lower()
    fluff_phrase_count = 0
    fluff_phrases = []
    for phrase in FLUFF_PHRASES:
        count = lower_draft.count(phrase)
        if count:
            fluff_phrase_count += count
            fluff_phrases.append(phrase)

    estimated_reading_time_seconds = (
        int((word_count / WORDS_PER_MINUTE) * SECONDS_PER_MINUTE) if word_count else 0
    )

    return EditorDiagnostics(
        platform=platform,
        word_count=word_count,
        char_count=char_count,
        paragraph_count=paragraph_count,
        avg_paragraph_words=avg_paragraph_words,
        max_paragraph_words=max_paragraph_words,
        overlong_paragraph_count=overlong_paragraph_count,
        citation_count=citation_count,
        unique_source_ids=unique_source_ids,
        uncited_factual_sentences=uncited_factual_sentences,
        heading_count=heading_count,
        bullet_count=bullet_count,
        table_line_count=table_line_count,
        has_hook=has_hook,
        has_takeaway=has_takeaway,
        fluff_phrase_count=fluff_phrase_count,
        fluff_phrases=fluff_phrases,
        estimated_reading_time_seconds=estimated_reading_time_seconds,
    )