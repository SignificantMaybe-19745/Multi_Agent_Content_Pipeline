from __future__ import annotations

import re

from pydantic import BaseModel


WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")
CITATION_RE = re.compile(r"\[S(\d+)\]")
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
    citation_density_per_100_words: float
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
            citation_density_per_100_words=0.0,
            heading_count=0,
            bullet_count=0,
            table_line_count=0,
            has_hook=False,
            has_takeaway=False,
            fluff_phrase_count=0,
            fluff_phrases=[],
            estimated_reading_time_seconds=0,
        )

    paragraphs = [
        p.strip()
        for p in re.split(r"\n{2,}", draft)
        if p.strip()
    ]

    paragraph_word_counts = [
        _count_words(paragraph)
        for paragraph in paragraphs
    ]

    word_count = sum(paragraph_word_counts)
    char_count = len(draft)
    paragraph_count = len(paragraphs)

    avg_paragraph_words = (
        round(word_count / paragraph_count, 2)
        if paragraph_count
        else 0.0
    )

    max_paragraph_words = (
        max(paragraph_word_counts)
        if paragraph_word_counts
        else 0
    )

    overlong_paragraph_count = sum(
        1 for count in paragraph_word_counts if count > 70
    )

    citation_matches = CITATION_RE.findall(draft)
    citation_count = len(citation_matches)

    unique_source_ids = _sort_source_ids(
        {f"S{num}" for num in citation_matches}
    )

    citation_density_per_100_words = (
        round((citation_count / word_count) * 100, 3)
        if word_count
        else 0.0
    )

    heading_count = len(HEADING_RE.findall(draft))
    bullet_count = len(BULLET_RE.findall(draft))
    table_line_count = len(TABLE_LINE_RE.findall(draft))

    content_paragraphs = [
        paragraph
        for paragraph in paragraphs
        if not paragraph.lstrip().startswith("#")
    ]

    first_paragraph = (
        content_paragraphs[0]
        if content_paragraphs
        else paragraphs[0] if paragraphs else ""
    )

    last_paragraph = (
        content_paragraphs[-1]
        if content_paragraphs
        else ""
    )

    first_paragraph_words = _count_words(first_paragraph)

    hook_word_limit = 18 if platform == "linkedin" else 45

    has_hook = (
        first_paragraph_words > 0
        and first_paragraph_words <= hook_word_limit
        and not first_paragraph.lstrip().startswith("#")
    )

    takeaway_markers = [
        "takeaway",
        "key lesson",
        "bottom line",
        "conclusion",
        "what to watch",
        "recommendation",
        "final thought",
    ]

    has_takeaway = (
        "?" in last_paragraph
        or any(marker in last_paragraph.lower() for marker in takeaway_markers)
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
        int((word_count / 225.0) * 60)
        if word_count
        else 0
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
        citation_density_per_100_words=citation_density_per_100_words,
        heading_count=heading_count,
        bullet_count=bullet_count,
        table_line_count=table_line_count,
        has_hook=has_hook,
        has_takeaway=has_takeaway,
        fluff_phrase_count=fluff_phrase_count,
        fluff_phrases=fluff_phrases,
        estimated_reading_time_seconds=estimated_reading_time_seconds,
    )