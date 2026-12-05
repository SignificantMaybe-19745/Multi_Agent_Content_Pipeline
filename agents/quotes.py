"""Verbatim-quote verification against source text. Pure: no LLM calls, no I/O.

A verifier may paraphrase a claim, but its supporting quote must be copied from
the evidence. This module checks that, tolerating whitespace, case and
typographic differences, with a bounded fuzzy fallback.
"""

from __future__ import annotations

import difflib
import re
from typing import Final, Sequence

from graph.config import QUOTE_FUZZY_MIN_CHARS, QUOTE_FUZZY_THRESHOLD

_TYPOGRAPHIC_MAP: Final[dict[str, str]] = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "–": "-",
        "—": "-",
        "―": "-",
        "−": "-",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
    }
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """Lowercase, unify typographic quotes/dashes and collapse whitespace."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text.translate(_TYPOGRAPHIC_MAP)).strip().lower()


def _fuzzy_contains(quote: str, source: str, threshold: float) -> bool:
    """Anchor on the longest common substring, then score the aligned window.

    A global ratio against a 20k-char page would be meaningless; anchoring keeps
    this to two SequenceMatcher calls per source.
    """
    matcher = difflib.SequenceMatcher(None, quote, source, autojunk=False)
    match = matcher.find_longest_match(0, len(quote), 0, len(source))
    if match.size == 0:
        return False

    start = max(0, match.b - match.a)
    window = source[start : start + len(quote)]
    ratio = difflib.SequenceMatcher(None, quote, window, autojunk=False).ratio()
    return ratio >= threshold


def quote_found_in_sources(
    quote: str | None,
    texts: Sequence[str],
    threshold: float = QUOTE_FUZZY_THRESHOLD,
) -> bool:
    """True when the quote appears in at least one source text.

    Args:
        quote: Verifier-supplied supporting quote.
        texts: Full text (or excerpt fallback) of the claim's own cited sources.
        threshold: Minimum fuzzy ratio when exact normalised matching fails.

    Returns:
        False for an empty quote. Fuzzy matching is only attempted for quotes of
        at least QUOTE_FUZZY_MIN_CHARS characters, so tiny fragments cannot pass
        on a loose ratio.
    """
    normalized_quote = normalize_for_match(quote or "")
    if not normalized_quote:
        return False

    for text in texts:
        normalized_source = normalize_for_match(text)
        if not normalized_source:
            continue
        if normalized_quote in normalized_source:
            return True
        if len(normalized_quote) >= QUOTE_FUZZY_MIN_CHARS and _fuzzy_contains(
            normalized_quote, normalized_source, threshold
        ):
            return True

    return False