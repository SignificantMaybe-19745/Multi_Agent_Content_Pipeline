"""Shared citation and sentence helpers. Pure: no LLM calls, no I/O."""

from __future__ import annotations

import re
from typing import Any, Final, Iterable

CITATION_GROUP: Final[re.Pattern[str]] = re.compile(
    r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]"
)
_SOURCE_ID: Final[re.Pattern[str]] = re.compile(r"S\d+")
# Split after . ! ? unless a citation like "[S1]" follows immediately.
_SENTENCE_SPLIT: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?!\[\s*S\d)")
_EMPHASIS: Final[re.Pattern[str]] = re.compile(r"\*+")
_LIST_MARKER: Final[re.Pattern[str]] = re.compile(r"^\s*(?:[-•>]|\d+[.)])\s+")
_SPACE_BEFORE_PUNCT: Final[re.Pattern[str]] = re.compile(r"\s+([.,;:!?])")

MIN_CHECKABLE_WORDS: Final[int] = 6


def extract_cited_ids(text: str) -> list[str]:
    """Return unique source IDs in order of first appearance.

    Handles [S1], [S1][S2], [S1,S2] and [S1, S2].
    """
    seen: set[str] = set()
    result: list[str] = []
    for group in CITATION_GROUP.findall(text):
        for source_id in _SOURCE_ID.findall(group):
            if source_id not in seen:
                seen.add(source_id)
                result.append(source_id)
    return result


def strip_citations(text: str) -> str:
    """Remove citation tags and tidy the whitespace they leave behind."""
    text = CITATION_GROUP.sub("", text)
    text = " ".join(text.split())
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def split_sentences(text: str) -> list[str]:
    """Split a draft into sentences, dropping headers, tables, emphasis and list markers."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        line = _LIST_MARKER.sub("", _EMPHASIS.sub("", line)).strip()
        sentences.extend(part.strip() for part in _SENTENCE_SPLIT.split(line) if part.strip())
    return sentences


def is_checkable_uncited(sentence: str, min_words: int = MIN_CHECKABLE_WORDS) -> bool:
    """Heuristic: does an uncited sentence look like a factual claim?

    Questions, short fragments and "Takeaway" lines are not checkable.
    """
    if len(sentence.split()) < min_words or sentence.endswith("?"):
        return False
    return not sentence.lower().startswith("takeaway")


def find_uncited_sentences(draft: str, min_words: int = MIN_CHECKABLE_WORDS) -> list[str]:
    """Return factual-looking sentences that carry no [S#] citation."""
    return [
        sentence
        for sentence in split_sentences(draft)
        if not CITATION_GROUP.search(sentence)
        and is_checkable_uncited(sentence, min_words)
    ]


def citation_coverage(draft: str, claims: Iterable[Any]) -> float:
    """Fraction of cited source IDs touched by at least one checked claim.

    1.0 means every source the draft cites was fact-checked. A low value means
    part of the draft escaped verification. Claims only need a .source_ids attribute.

    Caveat: this is source-ID coverage, not sentence coverage. A draft citing S1
    in five sentences with only one checked still scores 1.0.
    """
    cited = set(extract_cited_ids(draft))
    if not cited:
        return 1.0
    checked = {source_id for claim in claims for source_id in claim.source_ids}
    return round(len(cited & checked) / len(cited), 4)