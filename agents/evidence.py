"""Deterministic evidence selection from page text. Pure: no LLM calls, no I/O.

Two modes share one interface so old and new evidence handling can be compared
on identical inputs:

- "passages": BM25-ranked passages from the source's full page text, returned in
  original page order.
- "excerpt":  the first N characters of the short excerpt (legacy behaviour).

Sources are duck-typed: id, url, title, excerpt are required; full_text is read
defensively so this module works before and after the Source model gains it.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from typing import Final, Literal, Protocol, Sequence

from graph.config import (
    BM25_B,
    BM25_K1,
    BOILERPLATE_LINE_MAX_CHARS,
    BOILERPLATE_MARKER_HITS,
    EVIDENCE_JOIN,
    EVIDENCE_LABEL,
    MAX_PASSAGE_LINK_COUNT,
    MIN_EVIDENCE_CHARS,
    MIN_PASSAGE_ALPHA_RATIO,
    MIN_PASSAGE_CHARS,
    NUMBER_MATCH_BOOST,
    PARAGRAPH_OVERFLOW_RATIO,
    PASSAGE_CHARS,
    RARE_TERM_BOOST,
    RAW_PAGE_CHARS_CAP,
    SCORE_PRECISION,
)

from graph.config import (
    NEAR_DUPLICATE_JACCARD,
    SOURCE_EXCERPT_CHARS,
    WORD_SHINGLE_SIZE,
)

EvidenceMode = Literal["passages", "excerpt"]

_PARAGRAPH_RE: Final[re.Pattern[str]] = re.compile(r"\n{2,}")
_SENTENCE_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9]+")
_LINK_RE: Final[re.Pattern[str]] = re.compile(r"https?://|www\.", re.IGNORECASE)
_HORIZONTAL_WS_RE: Final[re.Pattern[str]] = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")

BOILERPLATE_MARKERS: Final[tuple[str, ...]] = (
    "cookie",
    "privacy policy",
    "terms of service",
    "all rights reserved",
    "sign in",
    "log in",
    "subscribe",
    "newsletter",
    "share this",
    "related articles",
    "read more",
    "skip to content",
    "follow us",
    "advertisement",
)

STOPWORDS: Final[frozenset[str]] = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can cannot could did do does doing down
    during each few for from further had has have having he her here hers herself
    him himself his how i if in into is it its itself me more most my myself no nor
    not of off on once only or other ought our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where
    which while who whom why with would you your yours yourself yourselves
    """.split()
)


class EvidenceSource(Protocol):
    """Structural type for graph.state.Source."""

    id: str
    url: str
    title: str
    excerpt: str


@dataclass(frozen=True)
class Passage:
    """A candidate evidence passage.

    Attributes:
        index: Position in original page order.
        text: Whitespace-normalised passage text.
        score: Relevance score against a query; 0.0 before ranking.
    """

    index: int
    text: str
    score: float = 0.0


@dataclass(frozen=True)
class QueryProfile:
    """Normalised query representation used for scoring."""

    terms: tuple[str, ...]
    numbers: frozenset[str]
    emphasis: frozenset[str]


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #


def _is_boilerplate_line(line: str) -> bool:
    """True for short lines that look like navigation or consent chrome."""
    if len(line) > BOILERPLATE_LINE_MAX_CHARS:
        return False
    lowered = line.lower()
    return any(marker in lowered for marker in BOILERPLATE_MARKERS)


def _cut_at_boundary(text: str, cap: int) -> str:
    """Cut to cap, preferring a paragraph, sentence, then word boundary."""
    if len(text) <= cap:
        return text
    window = text[:cap]
    floor = cap // 2
    for separator in ("\n\n", ". ", "! ", "? ", "\n", " "):
        position = window.rfind(separator)
        if position > floor:
            return window[: position + len(separator)].rstrip()
    return window.rstrip()


def clean_page_text(text: str, cap: int = RAW_PAGE_CHARS_CAP) -> str:
    """Normalise page text for passage splitting.

    Collapses horizontal whitespace and drops boilerplate lines, but PRESERVES
    paragraph breaks so passage splitting can respect them.

    Args:
        text: Raw page text.
        cap: Maximum stored characters per page.

    Returns:
        Cleaned text, at most cap characters, without an ellipsis marker.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []

    for raw_line in normalized.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
        if not line:
            kept.append("")
            continue
        if _is_boilerplate_line(line):
            continue
        kept.append(line)

    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(kept)).strip()
    return _cut_at_boundary(cleaned, cap)


# --------------------------------------------------------------------------- #
# Passage splitting
# --------------------------------------------------------------------------- #


def _pack_sentences(paragraph: str, target_chars: int) -> list[str]:
    """Greedily pack sentences into chunks of about target_chars."""
    sentences = [s.strip() for s in _SENTENCE_RE.split(paragraph) if s.strip()]
    chunks: list[str] = []
    buffer = ""

    for sentence in sentences:
        if len(sentence) > target_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(textwrap.wrap(sentence, width=target_chars))
            continue

        candidate = sentence if not buffer else f"{buffer} {sentence}"
        if len(candidate) <= target_chars:
            buffer = candidate
        else:
            chunks.append(buffer)
            buffer = sentence

    if buffer:
        chunks.append(buffer)
    return chunks


def _chunk_paragraphs(paragraphs: Sequence[str], target_chars: int) -> list[str]:
    """Group paragraphs into chunks, splitting oversized ones by sentence."""
    overflow = int(target_chars * PARAGRAPH_OVERFLOW_RATIO)
    chunks: list[str] = []
    buffer = ""

    for paragraph in paragraphs:
        if len(paragraph) > overflow:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_pack_sentences(paragraph, target_chars))
            continue

        candidate = paragraph if not buffer else f"{buffer}\n\n{paragraph}"
        if len(candidate) <= target_chars:
            buffer = candidate
        else:
            chunks.append(buffer)
            buffer = paragraph

    if buffer:
        chunks.append(buffer)
    return chunks


def _is_junk_passage(text: str) -> bool:
    """True for passages that are chrome, link lists, or mostly punctuation."""
    lowered = text.lower()
    hits = sum(1 for marker in BOILERPLATE_MARKERS if marker in lowered)
    if hits >= BOILERPLATE_MARKER_HITS:
        return True
    if len(_LINK_RE.findall(text)) > MAX_PASSAGE_LINK_COUNT:
        return True
    alpha = sum(1 for char in text if char.isalpha())
    return alpha / max(1, len(text)) < MIN_PASSAGE_ALPHA_RATIO


def split_passages(
    text: str,
    target_chars: int = PASSAGE_CHARS,
    min_chars: int = MIN_PASSAGE_CHARS,
) -> list[Passage]:
    """Split page text into candidate passages in original page order.

    Args:
        text: Cleaned page text (paragraph breaks preserved).
        target_chars: Target passage length.
        min_chars: Discard passages shorter than this.

    Returns:
        Passages with ascending index, junk and duplicates removed.
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]
    chunks = _chunk_paragraphs(paragraphs, target_chars)

    passages: list[Passage] = []
    seen: set[str] = set()

    for chunk in chunks:
        normalized = " ".join(chunk.split())
        if len(normalized) < min_chars:
            continue
        if _is_junk_passage(normalized):
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        passages.append(Passage(index=len(passages), text=normalized))

    return passages


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #


def _tokens(text: str) -> list[str]:
    """Lowercased alphanumeric tokens."""
    return [token.lower() for token in _WORD_RE.findall(text)]


def build_query_profile(query: str) -> QueryProfile:
    """Extract scoring terms, numbers and emphasis tokens from a query.

    Emphasis covers acronyms and mixed-case identifiers (HNSW, efSearch, IVF).
    Lowercase rare terms such as 'nprobe' are handled by BM25 idf instead.
    """
    raw_tokens = _WORD_RE.findall(query or "")
    terms = tuple(
        token.lower()
        for token in raw_tokens
        if len(token) > 1 and token.lower() not in STOPWORDS
    )
    numbers = frozenset(token for token in raw_tokens if token.isdigit())
    emphasis = frozenset(
        token.lower()
        for token in raw_tokens
        if token.isdigit()
        or (len(token) > 1 and (token.isupper() or any(c.isupper() for c in token[1:])))
    )
    return QueryProfile(terms=terms, numbers=numbers, emphasis=emphasis)


def score_passages(passages: Sequence[Passage], query: str) -> list[Passage]:
    """Score passages against a query with BM25 plus number/emphasis boosts.

    The corpus for idf is the set of passages of this one page.

    Args:
        passages: Candidate passages.
        query: Topic text (writer) or claim text (verifier).

    Returns:
        New Passage objects carrying scores, in the input order.
    """
    if not passages:
        return []

    profile = build_query_profile(query)
    if not profile.terms:
        return list(passages)

    documents = [_tokens(p.text) for p in passages]
    doc_count = len(documents)
    avg_length = sum(len(doc) for doc in documents) / doc_count or 1.0

    document_frequency: Counter[str] = Counter()
    for doc in documents:
        document_frequency.update(set(doc))

    scored: list[Passage] = []
    for passage, doc in zip(passages, documents):
        term_frequency = Counter(doc)
        doc_tokens = set(doc)
        length = len(doc) or 1
        score = 0.0

        for term in set(profile.terms):
            frequency = term_frequency.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            numerator = frequency * (BM25_K1 + 1)
            denominator = frequency + BM25_K1 * (1 - BM25_B + BM25_B * length / avg_length)
            score += idf * numerator / denominator

        score += NUMBER_MATCH_BOOST * sum(1 for n in profile.numbers if n in doc_tokens)
        score += RARE_TERM_BOOST * sum(1 for t in profile.emphasis if t in doc_tokens)

        scored.append(
            Passage(index=passage.index, text=passage.text, score=round(score, SCORE_PRECISION))
        )

    return scored


def select_passages(
    text: str,
    query: str,
    budget_chars: int,
    target_chars: int = PASSAGE_CHARS,
    min_chars: int = MIN_PASSAGE_CHARS,
) -> list[Passage]:
    """Pick the highest-scoring passages that fit a budget, in page order.

    Args:
        text: Cleaned page text.
        query: Relevance query.
        budget_chars: Maximum total characters of returned passage text.
        target_chars: Target passage length.
        min_chars: Minimum passage length.

    Returns:
        Chosen passages sorted by original page index. Deterministic.
    """
    if budget_chars <= 0:
        return []

    passages = split_passages(text, target_chars, min_chars)
    if not passages:
        return []

    ranked = sorted(score_passages(passages, query), key=lambda p: (-p.score, p.index))

    chosen: list[Passage] = []
    used = 0
    for passage in ranked:
        cost = len(passage.text) + (len(EVIDENCE_JOIN) if chosen else 0)
        if used + cost > budget_chars:
            continue
        chosen.append(passage)
        used += cost

    return sorted(chosen, key=lambda p: p.index)


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def select_source_evidence(
    source: EvidenceSource,
    query: str,
    budget_chars: int,
    mode: EvidenceMode = "passages",
    target_chars: int = PASSAGE_CHARS,
) -> str:
    """Select evidence text for one source under a character budget.

    Args:
        source: Object with id, url, title, excerpt and optionally full_text.
        query: Relevance query.
        budget_chars: Maximum characters of evidence text.
        mode: "passages" ranks full page text; "excerpt" reproduces legacy
            behaviour (first budget_chars of the short excerpt).
        target_chars: Target passage length in passages mode.

    Returns:
        Evidence text, at most budget_chars characters. Empty if nothing usable.
    """
    if budget_chars <= 0:
        return ""

    excerpt = getattr(source, "excerpt", "") or ""

    if mode == "excerpt":
        return excerpt[:budget_chars]

    full_text = getattr(source, "full_text", "") or ""
    if full_text.strip():
        chosen = select_passages(full_text, query, budget_chars, target_chars)
        if chosen:
            return EVIDENCE_JOIN.join(passage.text for passage in chosen)

    return excerpt[:budget_chars]


def _format_source_block(source: EvidenceSource, body: str) -> str:
    """Render one source's header and evidence body."""
    return f"[{source.id}] {source.title}\nURL: {source.url}\n{EVIDENCE_LABEL}\n{body}"


def build_evidence_block(
    sources: Sequence[EvidenceSource],
    query: str,
    per_source_chars: int,
    total_chars: int,
    mode: EvidenceMode = "passages",
    target_chars: int = PASSAGE_CHARS,
) -> str:
    """Build a formatted evidence block for several sources under two budgets.

    Args:
        sources: Sources in the order they should appear.
        query: Relevance query shared by all sources.
        per_source_chars: Maximum evidence characters per source.
        total_chars: Maximum characters of the whole returned block.
        mode: Evidence selection mode.
        target_chars: Target passage length in passages mode.

    Returns:
        Joined source blocks, never longer than total_chars. Deterministic.
    """
    if not sources or total_chars <= 0 or per_source_chars <= 0:
        return ""

    blocks: list[str] = []
    used = 0

    for source in sources:
        header = _format_source_block(source, "")
        separator_cost = len(EVIDENCE_JOIN) if blocks else 0
        available = total_chars - used - separator_cost - len(header)
        budget = min(per_source_chars, available)

        if budget < MIN_EVIDENCE_CHARS:
            break

        body = select_source_evidence(source, query, budget, mode, target_chars)
        if not body:
            continue

        block = _format_source_block(source, body)
        cost = len(block) + separator_cost
        if used + cost > total_chars:
            break

        blocks.append(block)
        used += cost

    return EVIDENCE_JOIN.join(blocks)

# --------------------------------------------------------------------------- #
# Display excerpts and near-duplicate detection
# --------------------------------------------------------------------------- #


def make_excerpt(text: str, chars: int = SOURCE_EXCERPT_CHARS) -> str:
    """Build short display text, cut at a sentence boundary, without ellipsis.

    Args:
        text: Source text (page text or snippet).
        chars: Maximum excerpt length.

    Returns:
        Whitespace-normalised text of at most chars characters.
    """
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= chars:
        return cleaned

    window = cleaned[:chars]
    floor = chars // 2
    boundary = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if boundary > floor:
        return window[: boundary + 1].rstrip()

    space = window.rfind(" ")
    return (window[:space] if space > 0 else window).rstrip()


def _word_shingles(text: str, size: int = WORD_SHINGLE_SIZE) -> frozenset[tuple[str, ...]]:
    """Word-level shingles. No hashing, so results are process-independent."""
    words = _WORD_RE.findall((text or "").lower())
    if not words:
        return frozenset()
    if len(words) < size:
        return frozenset([tuple(words)])
    return frozenset(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def jaccard_similarity(
    text_a: str,
    text_b: str,
    size: int = WORD_SHINGLE_SIZE,
) -> float:
    """Shingle Jaccard similarity in [0, 1]. Two empty texts score 0.0."""
    a = _word_shingles(text_a, size)
    b = _word_shingles(text_b, size)
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def is_near_duplicate(
    text_a: str,
    text_b: str,
    threshold: float = NEAR_DUPLICATE_JACCARD,
    size: int = WORD_SHINGLE_SIZE,
) -> bool:
    """True when two page texts are near-duplicates.

    Empty text is never a duplicate, so sources without page text are kept and
    deduplicated by URL instead.
    """
    if not text_a.strip() or not text_b.strip():
        return False
    return jaccard_similarity(text_a, text_b, size) >= threshold


def rank_sources_by_relevance(
    sources: Sequence[EvidenceSource],
    query: str,
    top_k: int,
    target_chars: int = PASSAGE_CHARS,
) -> list[EvidenceSource]:
    """Return the top_k sources whose best passage scores highest for a query.

    Used when scoring ungrounded text: the claim cites nothing, so candidate
    sources must be retrieved. Ties break on source id for determinism.
    """
    if not sources or top_k <= 0:
        return []

    scored: list[tuple[float, str, EvidenceSource]] = []
    for source in sources:
        text = getattr(source, "full_text", "") or getattr(source, "excerpt", "")
        passages = select_passages(text, query, budget_chars=target_chars, target_chars=target_chars)
        best = max((p.score for p in passages), default=0.0)
        scored.append((best, source.id, source))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [source for _, _, source in scored[:top_k]]