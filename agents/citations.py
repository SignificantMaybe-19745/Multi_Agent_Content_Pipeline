"""Shared citation and sentence helpers. Pure: no LLM calls, no I/O."""

from __future__ import annotations

import re
from typing import Any, Final, Iterable

CITATION_GROUP: Final[re.Pattern[str]] = re.compile(
    r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]"
)
_SOURCE_ID: Final[re.Pattern[str]] = re.compile(r"S\d+")
# Split after . ! ? unless a citation like "[S1]" follows immediately.
# Split after . ! ? only when the next token starts a new sentence. The uppercase
# requirement prevents splitting on "vs.", "e.g.", "i.e.", "Dr." and initials.
_SENTENCE_SPLIT: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])(?!\[\s*S\d)"
)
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


_DISCOURSE_MARKERS: Final[tuple[str, ...]] = (
    "in other words", "consequently", "thus", "therefore", "this article",
    "this section", "below we", "above we", "note that", "as shown",
    "in summary", "to put it", "in short", "overall,",
)

RECOMMENDATION_MARKERS: Final[tuple[str, ...]] = (
    "must be",
    "should be",
    "we must",
    "we should",
    "needs to be",
    "it is essential",
    "is insufficient",
    "arguably",
    "in my view",
    "i argue",
)


def looks_like_recommendation(sentence: str) -> bool:
    """True for narrow modal/stance constructions, not for factual statements.

    Deliberately conservative: a false positive here hides an invented fact.
    """
    lowered = sentence.lower()
    return any(marker in lowered for marker in RECOMMENDATION_MARKERS)

def split_sentences(text: str, include_bullets: bool = True) -> list[str]:
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("|"):
            continue
        if bool(_LIST_MARKER.match(line)) and not include_bullets:
            continue
        line = _LIST_MARKER.sub("", _EMPHASIS.sub("", line)).strip()
        sentences.extend(part.strip() for part in _SENTENCE_SPLIT.split(line) if part.strip())
    return sentences

def is_checkable_uncited(
    sentence: str,
    min_words: int = MIN_CHECKABLE_WORDS,
    skip_recommendations: bool = False,
) -> bool:
    """Heuristic: does an uncited sentence look like a factual claim?

    Questions, short fragments, discourse connectives, bylines and takeaway
    lines are not checkable. Recommendations are only skipped when explicitly
    requested, because skipping them can conceal invented facts.
    """
    if len(sentence.split()) < min_words or sentence.endswith("?"):
        return False
    lowered = sentence.lower().lstrip()
    if lowered.startswith("takeaway"):
        return False
    if lowered.startswith(("by ", "written by ", "author:")):
        return False
    if any(lowered.startswith(marker) for marker in _DISCOURSE_MARKERS):
        return False
    if skip_recommendations and looks_like_recommendation(sentence):
        return False
    return True

def find_uncited_sentences(draft: str, min_words: int = MIN_CHECKABLE_WORDS) -> list[str]:
    """Return factual-looking sentences that carry no [S#] citation.

    Bullets are excluded here: they inherit their section's citation and are
    still verified by extract_claims_by_sentence, which keeps include_bullets=True.
    """
    return [
        sentence
        for sentence in split_sentences(draft, include_bullets=False)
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