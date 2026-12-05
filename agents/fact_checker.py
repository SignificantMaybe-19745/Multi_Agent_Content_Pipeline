from __future__ import annotations

import os
import re
import time
from agents.evidence import rank_sources_by_relevance
from graph.config import SCORING_CANDIDATE_SOURCES
from typing import Any, Final, Literal, NamedTuple
from graph.config import QUOTE_GUARDRAIL_DOWNGRADES_VERDICT

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from agents.citations import (
    citation_coverage,
    extract_cited_ids,
    is_checkable_uncited,
    split_sentences,
    strip_citations,
)
from agents.json_utils import extract_json
from agents.llm import invoke_llm_with_fallback, invoke_structured_with_fallback
from graph.state import Claim, Source, Verdict
import logging

from agents.evidence import EvidenceMode, build_evidence_block
from agents.quotes import quote_found_in_sources
from graph.config import (
    CLAIM_HEADER_OVERHEAD,
    MAX_PROMPT_CHARS,
    MIN_EVIDENCE_CHARS,
    PASSAGE_CHARS,
    QUOTE_NOT_FOUND_REASON,
    VERIFIER_EVIDENCE_CHARS_PER_CLAIM,
)

logger = logging.getLogger(__name__)

ExtractionMode = Literal["sentence", "llm"]
SourceScope = Literal["cited", "all"]

VERIFICATION_FAILED_PREFIX: Final[str] = "Verification failed:"
VERIFIER_MISSING_PREFIX: Final[str] = "Verifier did not return"
VERIFICATION_ERROR_PREFIXES: Final[tuple[str, ...]] = (
    VERIFICATION_FAILED_PREFIX,
    VERIFIER_MISSING_PREFIX,
)


def is_verification_error(reason: str | None) -> bool:
    """True when a claim's reason records an infrastructure failure, not a real verdict."""
    return reason is not None and reason.startswith(VERIFICATION_ERROR_PREFIXES)


class ExtractedClaim(BaseModel):
    text: str
    source_ids: list[str] = Field(default_factory=list)


class ExtractedClaims(BaseModel):
    claims: list[ExtractedClaim] = Field(default_factory=list)


class VerificationItem(BaseModel):
    claim_id: str
    verdict: Verdict
    reason: str
    quote: str | None = None

    @field_validator("verdict", mode="before")
    @classmethod
    def normalize_verdict(cls, value: Any) -> Any:
        if isinstance(value, str):
            v = value.strip().upper()

            if v in {"SUPPORT", "SUPPORTED"}:
                return "SUPPORTED"

            if v in {"CONTRADICT", "CONTRADICTED"}:
                return "CONTRADICTED"

            if v in {
                "UNSUPPORT",
                "UNSUPPORTED",
                "NOT_SUPPORTED",
                "NOT SUPPORTED",
            }:
                return "UNSUPPORTED"

        return value


class VerificationBatch(BaseModel):
    results: list[VerificationItem] = Field(default_factory=list)


class PendingClaim(BaseModel):
    id: str
    text: str
    source_ids: list[str] = Field(default_factory=list)


class FactCheckedClaim(BaseModel):
    id: str
    text: str
    source_ids: list[str]
    verdict: Verdict
    reason: str
    quote: str | None = None
    quote_verified: bool | None = None


class FactCheckReport(BaseModel):
    topic: str
    platform: str
    total_claims: int
    supported: int
    contradicted: int
    unsupported: int
    unsupported_rate: float
    contradicted_rate: float
    claims_truncated: bool
    extraction_failures: int
    verification_failures: int
    claims: list[FactCheckedClaim]
    coverage: float = 1.0
    reused_claims: int = 0
    quote_failures: int = 0


def _source_sort_key(source_id: str) -> int:
    if source_id.startswith("S") and source_id[1:].isdigit():
        return int(source_id[1:])
    return 10**9


def _sort_source_ids(source_ids: set[str]) -> list[str]:
    return sorted(source_ids, key=_source_sort_key)


def normalize_source_ids(
    source_ids: list[str],
    valid_source_ids: set[str],
) -> list[str]:
    seen = set()
    result = []

    for source_id in source_ids:
        source_id = str(source_id).strip().upper()

        if source_id not in valid_source_ids:
            continue

        if source_id in seen:
            continue

        seen.add(source_id)
        result.append(source_id)

    return _sort_source_ids(set(result))


def normalize_claim_text(text: str) -> str:
    text = strip_citations(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def _hard_split(block: str, max_chars: int) -> list[str]:
    return [
        block[i : i + max_chars]
        for i in range(0, len(block), max_chars)
    ]


def split_draft_into_chunks(draft: str, max_chars: int = 3000) -> list[str]:
    draft = draft.strip()

    if not draft:
        return []

    if len(draft) <= max_chars:
        return [draft]

    blocks = re.split(r"\n{2,}", draft)
    chunks = []
    current = ""

    for block in blocks:
        block = block.strip()

        if not block:
            continue

        if len(block) > max_chars:
            if current:
                chunks.append(current)
                current = ""

            chunks.extend(_hard_split(block, max_chars))
            continue

        candidate = block if not current else current + "\n\n" + block

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block

    if current:
        chunks.append(current)

    return chunks


def extract_claims_from_chunk(
    chunk: str,
    valid_source_ids: set[str],
    provider: str | None = None,
    max_claims_per_chunk: int = 10,
) -> tuple[list[ExtractedClaim], int]:
    if not chunk.strip():
        return [], 0

    valid_ids_text = (
        ", ".join(_sort_source_ids(valid_source_ids))
        if valid_source_ids
        else "NONE"
    )

    system_prompt = """You are a meticulous fact-checking claim extractor.

Your job is to extract atomic factual claims from a draft.

Rules:
- One claim per cited sentence. Only split a sentence if it contains clearly independent facts.
- Do not extract opinions, predictions, rhetorical questions, or style comments.
- Preserve the meaning, but rewrite each claim clearly.
- Include source IDs only if they are attached to that factual statement.
- Do not invent source IDs.
- Use only valid source IDs from the provided list.
- If there are no factual claims, return an empty list.
"""

    human_prompt = f"""Valid source IDs: {valid_ids_text}

Draft chunk:
{chunk}

Return JSON in exactly this format:

{{
  "claims": [
    {{
      "text": "atomic factual claim",
      "source_ids": ["S1"]
    }}
  ]
}}
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    try:
        extracted, _ = invoke_structured_with_fallback(
            schema=ExtractedClaims,
            messages=messages,
            provider=provider,
            temperature=0.0,
            run_name="fact_checker.extract_claims",
        )

    except Exception:
        try:
            response, _ = invoke_llm_with_fallback(
                messages=messages,
                provider=provider,
                temperature=0.0,
                run_name="fact_checker.extract_claims.fallback",
            )

            data = extract_json(response.content)

            if isinstance(data, list):
                data = {"claims": data}

            if not isinstance(data, dict):
                data = {"claims": []}

            extracted = ExtractedClaims.model_validate(data)

        except Exception:
            return [], 1

    claims: list[ExtractedClaim] = []

    for item in extracted.claims[:max_claims_per_chunk]:
        text = str(item.text).strip()

        if not text:
            continue

        combined_source_ids = list(item.source_ids) + extract_cited_ids(text)
        source_ids = normalize_source_ids(combined_source_ids, valid_source_ids)

        claims.append(
            ExtractedClaim(
                text=text,
                source_ids=source_ids,
            )
        )

    return claims, 0


def dedupe_extracted_claims(
    claims: list[ExtractedClaim],
) -> list[ExtractedClaim]:
    seen = set()
    result = []

    for claim in claims:
        key = normalize_claim_text(claim.text)

        if not key:
            continue

        if key in seen:
            continue

        seen.add(key)
        result.append(claim)

    return result


def extract_claims_by_sentence(
    draft: str,
    valid_source_ids: set[str],
    skip_recommendations: bool = False,
) -> list[ExtractedClaim]:
    """Deterministic extraction: one claim per sentence, no LLM call.

    Cited sentences always become claims. Uncited sentences become claims only
    if they look factual, so an invented example is caught as UNSUPPORTED.
    """
    claims: list[ExtractedClaim] = []
    for sentence in split_sentences(draft):
        cited_ids = extract_cited_ids(sentence)
        if not cited_ids and not is_checkable_uncited(sentence, skip_recommendations=skip_recommendations):
            continue
        text = strip_citations(sentence)
        if not text:
            continue
        claims.append(
            ExtractedClaim(
                text=text,
                source_ids=normalize_source_ids(cited_ids, valid_source_ids),
            )
        )
    return claims

class CachedVerdict(NamedTuple):
    """A verdict worth reusing when the same claim reappears in a later round."""

    verdict: Verdict
    reason: str
    quote: str | None


ClaimKey = tuple[str, tuple[str, ...]]


def claim_key(text: str, source_ids: list[str]) -> ClaimKey:
    """Cache key: normalized claim text plus the sources it cites."""
    return normalize_claim_text(text), tuple(source_ids)


def build_verdict_cache(prior_claims: list[Claim] | None) -> dict[ClaimKey, CachedVerdict]:
    """Index the previous round's real verdicts by claim key.

    Verification errors and claims without sources are never cached, so they
    are retried or recomputed instead of being frozen in.
    """
    cache: dict[ClaimKey, CachedVerdict] = {}
    for claim in prior_claims or []:
        if claim.verdict is None or not claim.source_ids:
            continue
        if is_verification_error(claim.reason):
            continue
        cache[claim_key(claim.text, claim.source_ids)] = CachedVerdict(
            verdict=claim.verdict,
            reason=claim.reason or "",
            quote=claim.quote,
        )
    return cache


VERIFIER_SYSTEM_PROMPT: Final[str] = """You are a strict fact-checker.

Verify each claim using ONLY the evidence printed under that claim.

Verdict definitions:
- SUPPORTED: every specific detail in the claim appears in that claim's evidence.
- CONTRADICTED: that claim's evidence clearly states the opposite.
- UNSUPPORTED: that claim's evidence is missing any specific detail.

Rules:
- Do not use outside knowledge.
- Evidence printed under another claim does NOT count. Only the claim's own
  cited sources may support it.
- Every specific detail must be present: numbers, named methods, named systems,
  mechanisms, and causal statements. Paraphrase is fine; invention is not.
- If the claim adds a mechanism, number or cause the evidence does not state,
  the verdict is UNSUPPORTED even when the general topic matches.
- Do not broaden a claim ("most", "all", "only", "always") beyond the evidence.
- Every result must include the exact claim_id.
- For SUPPORTED or CONTRADICTED, quote should be a short span copied from that
  claim's evidence. Prefer exact wording; do not invent a quote.
- For UNSUPPORTED, quote may be null.
- Modal strength must match. If the evidence hedges ("may", "can", "often",
  "challenging") and the claim asserts certainty or extremity ("always",
  "prohibitive", "best", "fundamentally"), the verdict is UNSUPPORTED.
- Comparative and superlative claims ("best in ", "dominant","worst")
  require the evidence to make that comparison explicitly.
"""

_VERIFIER_RESPONSE_FORMAT: Final[str] = """Return JSON in exactly this format:

{
  "results": [
    {
      "claim_id": "C1",
      "verdict": "SUPPORTED",
      "reason": "short explanation",
      "quote": "verbatim quote from this claim's evidence"
    }
  ]
}
"""


def _claim_evidence(
    claim: PendingClaim,
    sources_by_id: dict[str, Source],
    budget_chars: int,
    mode: EvidenceMode,
    passage_chars: int,
) -> str:
    """Evidence for one claim, drawn only from its own cited sources."""
    cited = [sources_by_id[sid] for sid in claim.source_ids if sid in sources_by_id]
    if not cited:
        return ""

    per_source = max(MIN_EVIDENCE_CHARS, budget_chars // len(cited))
    return build_evidence_block(
        sources=cited,
        query=claim.text,
        per_source_chars=per_source,
        total_chars=budget_chars,
        mode=mode,
        target_chars=passage_chars,
    )


def _format_claim_with_evidence(claim: PendingClaim, evidence: str) -> str:
    """Render one claim and its own evidence as a prompt block."""
    cited = ", ".join(claim.source_ids) if claim.source_ids else "NONE"
    return (
        f"CLAIM {claim.id}\n"
        f"cited_sources: {cited}\n"
        f"claim: {claim.text}\n"
        f"EVIDENCE FOR {claim.id} (only these sources may support it):\n"
        f"{evidence or '(no evidence available)'}"
    )


def _claim_source_texts(
    claim: PendingClaim,
    sources_by_id: dict[str, Source],
) -> list[str]:
    """Full text of a claim's own cited sources, falling back to the excerpt."""
    texts: list[str] = []
    for source_id in claim.source_ids:
        source = sources_by_id.get(source_id)
        if source is None:
            continue
        texts.append(getattr(source, "full_text", "") or source.excerpt)
    return texts


def plan_batches(
    claims: list[PendingClaim],
    batch_size: int,
    evidence_chars_per_claim: int,
    max_prompt_chars: int,
) -> list[list[PendingClaim]]:
    """Partition claims so each batch's prompt stays inside the size limit.

    Uses an upper-bound estimate per claim (text + full evidence budget +
    header), so the actual prompt can only be smaller. Pure and deterministic.

    Args:
        claims: Claims needing verification, in order.
        batch_size: Maximum claims per batch.
        evidence_chars_per_claim: Evidence budget per claim.
        max_prompt_chars: Prompt size limit.

    Returns:
        Ordered batches, each non-empty.
    """
    if not claims:
        return []

    base = len(VERIFIER_SYSTEM_PROMPT) + len(_VERIFIER_RESPONSE_FORMAT)
    batches: list[list[PendingClaim]] = []
    current: list[PendingClaim] = []
    used = base

    for claim in claims:
        cost = len(claim.text) + evidence_chars_per_claim + CLAIM_HEADER_OVERHEAD
        if current and (used + cost > max_prompt_chars or len(current) >= batch_size):
            batches.append(current)
            current = []
            used = base
        current.append(claim)
        used += cost

    if current:
        batches.append(current)
    return batches

def verify_claim_batch(
    claims: list[PendingClaim],
    sources_by_id: dict[str, Source],
    provider: str | None = None,
    *,
    evidence_mode: EvidenceMode = "passages",
    passage_chars: int = PASSAGE_CHARS,
    evidence_chars_per_claim: int = VERIFIER_EVIDENCE_CHARS_PER_CLAIM,
    max_prompt_chars: int = MAX_PROMPT_CHARS,
) -> tuple[list[FactCheckedClaim], int]:
    """Verify claims against per-claim evidence, then guard the quotes in code.

    Each claim sees passages ranked by its own text, from its own cited sources
    only. A SUPPORTED or CONTRADICTED verdict whose quote cannot be found in
    those sources is downgraded to UNSUPPORTED with QUOTE_NOT_FOUND_REASON.
    That downgrade is a real verdict, not a verification-infrastructure error.

    Returns:
        (checked claims in input order, infrastructure failure count)
    """
    if not claims:
        return [], 0

    evidence_by_claim = {
        claim.id: _claim_evidence(
            claim, sources_by_id, evidence_chars_per_claim, evidence_mode, passage_chars
        )
        for claim in claims
    }

    if not any(evidence_by_claim.values()):
        return [
            FactCheckedClaim(
                id=claim.id,
                text=claim.text,
                source_ids=claim.source_ids,
                verdict=Verdict.UNSUPPORTED,
                reason="No valid source evidence available for this claim.",
                quote=None,
            )
            for claim in claims
        ], 0

    claims_text = "\n\n".join(
        _format_claim_with_evidence(claim, evidence_by_claim[claim.id]) for claim in claims
    )
    human_prompt = f"{claims_text}\n\n{_VERIFIER_RESPONSE_FORMAT}"

    prompt_chars = len(VERIFIER_SYSTEM_PROMPT) + len(human_prompt)
    if prompt_chars > max_prompt_chars:
        logger.warning(
            "verifier prompt %d chars exceeds limit %d; reduce batch size",
            prompt_chars,
            max_prompt_chars,
        )

    messages = [
        SystemMessage(content=VERIFIER_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    try:
        verification, _ = invoke_structured_with_fallback(
            schema=VerificationBatch,
            messages=messages,
            provider=provider,
            temperature=0.0,
            run_name="fact_checker.verify_claims",
        )

    except Exception:
        try:
            response, _ = invoke_llm_with_fallback(
                messages=messages,
                provider=provider,
                temperature=0.0,
                run_name="fact_checker.verify_claims.fallback",
            )

            data = extract_json(response.content)
            if isinstance(data, list):
                data = {"results": data}
            if not isinstance(data, dict):
                data = {"results": []}
            verification = VerificationBatch.model_validate(data)

        except Exception as exc:
            return [
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=Verdict.UNSUPPORTED,
                    reason=f"{VERIFICATION_FAILED_PREFIX} {exc}",
                    quote=None,
                )
                for claim in claims
            ], 1

    result_by_id = {
        str(item.claim_id).strip().upper(): item for item in verification.results
    }

    checked: list[FactCheckedClaim] = []

    for claim in claims:
        item = result_by_id.get(claim.id.upper())

        if item is None:
            checked.append(
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=Verdict.UNSUPPORTED,
                    reason=f"{VERIFIER_MISSING_PREFIX} a result for this claim.",
                    quote=None,
                )
            )
            continue

        verdict = item.verdict
        reason = str(item.reason).strip()
        quote = str(item.quote).strip() if item.quote else None

        quote_verified: bool | None = None
        if verdict in (Verdict.SUPPORTED, Verdict.CONTRADICTED):
            quote_verified = quote_found_in_sources(
                quote, _claim_source_texts(claim, sources_by_id)
            )
            if not quote_verified:
                logger.info("quote unverified for %s (%s)", claim.id, verdict.value)
                if QUOTE_GUARDRAIL_DOWNGRADES_VERDICT:
                    verdict = Verdict.UNSUPPORTED
                    reason = QUOTE_NOT_FOUND_REASON
                    quote = None

        checked.append(
            FactCheckedClaim(
                id=claim.id,
                text=claim.text,
                source_ids=claim.source_ids,
                verdict=verdict,
                reason=reason,
                quote=quote,
                quote_verified=quote_verified
            )
        )

    return checked, 0

def _extract_claims(
    draft: str,
    valid_source_ids: set[str],
    mode: ExtractionMode,
    provider: str | None,
    chunk_chars: int,
    max_claims_per_chunk: int,
    skip_recommendations: bool = False,
) -> tuple[list[ExtractedClaim], int]:
    """Extract claims with the chosen strategy. Returns (claims, extraction_failures)."""
    if mode == "sentence":
        return extract_claims_by_sentence(draft, valid_source_ids, skip_recommendations), 0
    if mode != "llm":
        raise ValueError(f"Unknown extraction mode: {mode!r}. Use 'sentence' or 'llm'.")

    chunks = split_draft_into_chunks(draft=draft, max_chars=chunk_chars)
    sleep_seconds = float(os.getenv("FACT_CHECK_CHUNK_SLEEP_SECONDS", "0.5"))
    claims: list[ExtractedClaim] = []
    failures = 0

    for index, chunk in enumerate(chunks):
        chunk_claims, chunk_failures = extract_claims_from_chunk(
            chunk=chunk,
            valid_source_ids=valid_source_ids,
            provider=provider,
            max_claims_per_chunk=max_claims_per_chunk,
        )
        claims.extend(chunk_claims)
        failures += chunk_failures
        if index < len(chunks) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return claims, failures

def _partition_claims(
    pending: list[PendingClaim],
    cache: dict[ClaimKey, CachedVerdict],
) -> tuple[list[FactCheckedClaim], list[PendingClaim], int]:
    """Split claims into (already resolved, needing LLM verification, reused count)."""
    resolved: list[FactCheckedClaim] = []
    to_verify: list[PendingClaim] = []
    reused = 0

    for claim in pending:
        if not claim.source_ids:
            resolved.append(
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=Verdict.UNSUPPORTED,
                    reason="Claim has no valid source citation.",
                    quote=None,
                )
            )
            continue

        cached = cache.get(claim_key(claim.text, claim.source_ids))
        if cached is not None:
            resolved.append(
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=cached.verdict,
                    reason=cached.reason,
                    quote=cached.quote,
                )
            )
            reused += 1
            continue

        to_verify.append(claim)

    return resolved, to_verify, reused


def _claim_sort_key(claim: FactCheckedClaim) -> int:
    if claim.id.startswith("C") and claim.id[1:].isdigit():
        return int(claim.id[1:])
    return 10**9


def run_fact_check(
    topic: str,
    platform: str,
    draft: str,
    sources: list[Source],
    provider: str | None = None,
    max_claims: int = 30,
    chunk_chars: int = 3000,
    max_claims_per_chunk: int = 10,
    batch_size: int = 5,
    extraction_mode: ExtractionMode = "sentence",
    prior_claims: list[Claim] | None = None,
    *,
    evidence_mode: EvidenceMode = "passages",
    passage_chars: int = PASSAGE_CHARS,
    evidence_chars_per_claim: int = VERIFIER_EVIDENCE_CHARS_PER_CLAIM,
    max_prompt_chars: int = MAX_PROMPT_CHARS,
    skip_recommendations: bool = False,
    source_scope: SourceScope = "cited",
    scoring_candidate_sources: int = SCORING_CANDIDATE_SOURCES,
) -> FactCheckReport:
    """Extract, verify and summarize the claims in a draft.

    Args:
        extraction_mode: "sentence" (deterministic) or "llm" (atomic claims).
        prior_claims: Previous round's verdicts; unchanged claims reuse them.
        evidence_mode: "passages" ranks full page text; "excerpt" is legacy.
        passage_chars: Target passage length.
        evidence_chars_per_claim: Evidence budget per claim, from its own sources.
        max_prompt_chars: Prompt size limit; batches are sized to respect it.
        skip_recommendations: Exclude uncited recommendation sentences from claims.
    """
    valid_source_ids = {source.id for source in sources}
    sources_by_id = {source.id: source for source in sources}

    if not draft.strip():
        return FactCheckReport(
            topic=topic,
            platform=platform,
            total_claims=0,
            supported=0,
            contradicted=0,
            unsupported=0,
            unsupported_rate=0.0,
            contradicted_rate=0.0,
            claims_truncated=False,
            extraction_failures=0,
            verification_failures=0,
            claims=[],
        )

    extracted, extraction_failures = _extract_claims(
        draft=draft,
        valid_source_ids=valid_source_ids,
        mode=extraction_mode,
        provider=provider,
        chunk_chars=chunk_chars,
        max_claims_per_chunk=max_claims_per_chunk,
        skip_recommendations=skip_recommendations,
    )

    deduped = dedupe_extracted_claims(extracted)
    claims_truncated = len(deduped) > max_claims
    deduped = deduped[:max_claims]

    pending = [
        PendingClaim(id=f"C{index}", text=claim.text, source_ids=claim.source_ids)
        for index, claim in enumerate(deduped, start=1)
    ]
    
    if source_scope == "all":
        all_sources = list(sources_by_id.values())
        for claim in pending:
            candidates = rank_sources_by_relevance(
                sources=all_sources,
                query=claim.text,
                top_k=scoring_candidate_sources,
                target_chars=passage_chars,
            )
            claim.source_ids = [source.id for source in candidates]

    checked, to_verify, reused = _partition_claims(pending, build_verdict_cache(prior_claims))

    verification_failures = 0
    batch_sleep_seconds = float(os.getenv("FACT_CHECK_BATCH_SLEEP_SECONDS", "1.0"))

    batches = plan_batches(
        claims=to_verify,
        batch_size=batch_size,
        evidence_chars_per_claim=evidence_chars_per_claim,
        max_prompt_chars=max_prompt_chars,
    )

    for index, batch in enumerate(batches):
        batch_checked, failures = verify_claim_batch(
            claims=batch,
            sources_by_id=sources_by_id,
            provider=provider,
            evidence_mode=evidence_mode,
            passage_chars=passage_chars,
            evidence_chars_per_claim=evidence_chars_per_claim,
            max_prompt_chars=max_prompt_chars,
        )
        checked.extend(batch_checked)
        verification_failures += failures

        if index < len(batches) - 1 and batch_sleep_seconds > 0:
            time.sleep(batch_sleep_seconds)

    checked.sort(key=_claim_sort_key)

    total = len(checked)
    verdicts = [claim.verdict for claim in checked]
    supported = verdicts.count(Verdict.SUPPORTED)
    contradicted = verdicts.count(Verdict.CONTRADICTED)
    unsupported = verdicts.count(Verdict.UNSUPPORTED)
    quote_failures = sum(1 for claim in checked if claim.quote_verified is False)

    return FactCheckReport(
        topic=topic,
        platform=platform,
        total_claims=total,
        supported=supported,
        contradicted=contradicted,
        unsupported=unsupported,
        unsupported_rate=round(unsupported / total, 4) if total else 0.0,
        contradicted_rate=round(contradicted / total, 4) if total else 0.0,
        claims_truncated=claims_truncated,
        extraction_failures=extraction_failures,
        verification_failures=verification_failures,
        claims=checked,
        coverage=citation_coverage(draft, checked),
        reused_claims=reused,
        quote_failures=quote_failures,
    )