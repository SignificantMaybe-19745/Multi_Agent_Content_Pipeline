from __future__ import annotations

import os
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from agents.json_utils import extract_json
from agents.llm import invoke_llm_with_fallback, invoke_structured_with_fallback
from graph.state import Source, Verdict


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


def _source_sort_key(source_id: str) -> int:
    if source_id.startswith("S") and source_id[1:].isdigit():
        return int(source_id[1:])
    return 10**9


def _sort_source_ids(source_ids: set[str]) -> list[str]:
    return sorted(source_ids, key=_source_sort_key)


def extract_citation_ids(text: str) -> list[str]:
    matches = re.findall(r"\[S(\d+)\]", text)

    seen = set()
    result = []

    for num in matches:
        source_id = f"S{num}"

        if source_id not in seen:
            seen.add(source_id)
            result.append(source_id)

    return result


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
    text = re.sub(r"\[S\d+\]", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = " ".join(text.split())
    return text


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
- One claim must contain one verifiable factual statement.
- Do not extract opinions, predictions, rhetorical questions, or style comments.
- Preserve the meaning, but rewrite each claim clearly.
- Include source IDs only if they are attached to that factual statement.
- Do not invent source IDs.
- Use only valid source IDs from the provided list.
- If a sentence contains multiple facts, split them into separate claims.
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

        combined_source_ids = list(item.source_ids) + extract_citation_ids(text)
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


def _format_sources_for_verification(sources: list[Source]) -> str:
    blocks = []

    for source in sources:
        excerpt = source.excerpt[:1200].replace("\n", " ").strip()

        block = f"""[{source.id}] {source.title}
URL: {source.url}
Excerpt: {excerpt}
"""
        blocks.append(block)

    return "\n\n".join(blocks)


def _format_claims_for_verification(claims: list[PendingClaim]) -> str:
    blocks = []

    for claim in claims:
        cited_sources = ", ".join(claim.source_ids) if claim.source_ids else "NONE"

        block = f"""claim_id: {claim.id}
claim: {claim.text}
cited_sources: {cited_sources}
"""
        blocks.append(block)

    return "\n\n".join(blocks)


def verify_claim_batch(
    claims: list[PendingClaim],
    sources_by_id: dict[str, Source],
    provider: str | None = None,
) -> tuple[list[FactCheckedClaim], int]:
    if not claims:
        return [], 0

    needed_source_ids = set()

    for claim in claims:
        needed_source_ids.update(claim.source_ids)

    evidence_sources = [
        sources_by_id[source_id]
        for source_id in _sort_source_ids(needed_source_ids)
        if source_id in sources_by_id
    ]

    if not evidence_sources:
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

    system_prompt = """You are a strict fact-checker.

Verify each claim using ONLY the provided source excerpts.

Verdict definitions:
- SUPPORTED: The source excerpt clearly supports the claim.
- CONTRADICTED: The source excerpt clearly contradicts the claim.
- UNSUPPORTED: The source excerpt does not contain enough evidence to verify the claim.

Rules:
- Do not use outside knowledge.
- Be conservative.
- If a claim is partially supported but missing an important detail, mark it UNSUPPORTED.
- If a claim contains a number, name, or specific mechanism, the source excerpt must clearly cover it.
- Every result must include the exact claim_id.
- For SUPPORTED or CONTRADICTED, include a short quote from the source excerpt.
- For UNSUPPORTED, quote can be null.
"""

    claims_text = _format_claims_for_verification(claims)
    sources_text = _format_sources_for_verification(evidence_sources)

    human_prompt = f"""Claims to verify:

{claims_text}

Source evidence:

{sources_text}

Return JSON in exactly this format:

{{
  "results": [
    {{
      "claim_id": "C1",
      "verdict": "SUPPORTED",
      "reason": "short explanation",
      "quote": "short source quote"
    }}
  ]
}}
"""

    messages = [
        SystemMessage(content=system_prompt),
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
                    reason=f"Verification failed: {exc}",
                    quote=None,
                )
                for claim in claims
            ], 1

    result_by_id = {
        str(item.claim_id).strip().upper(): item
        for item in verification.results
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
                    reason="Verifier did not return a result for this claim.",
                    quote=None,
                )
            )
        else:
            quote = str(item.quote).strip() if item.quote else None

            checked.append(
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=item.verdict,
                    reason=str(item.reason).strip(),
                    quote=quote,
                )
            )

    return checked, 0


def run_fact_check(
    topic: str,
    platform: str,
    draft: str,
    sources: list[Source],
    provider: str | None = None,
    max_claims: int = 20,
    chunk_chars: int = 3000,
    max_claims_per_chunk: int = 10,
    batch_size: int = 5,
) -> FactCheckReport:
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

    chunks = split_draft_into_chunks(draft=draft, max_chars=chunk_chars)

    extracted_claims: list[ExtractedClaim] = []
    extraction_failures = 0

    chunk_sleep_seconds = float(os.getenv("FACT_CHECK_CHUNK_SLEEP_SECONDS", "0.5"))

    for index, chunk in enumerate(chunks):
        chunk_claims, failures = extract_claims_from_chunk(
            chunk=chunk,
            valid_source_ids=valid_source_ids,
            provider=provider,
            max_claims_per_chunk=max_claims_per_chunk,
        )

        extracted_claims.extend(chunk_claims)
        extraction_failures += failures

        if index < len(chunks) - 1 and chunk_sleep_seconds > 0:
            time.sleep(chunk_sleep_seconds)

    deduped_claims = dedupe_extracted_claims(extracted_claims)

    claims_truncated = False

    if len(deduped_claims) > max_claims:
        deduped_claims = deduped_claims[:max_claims]
        claims_truncated = True

    pending_claims: list[PendingClaim] = []

    for index, claim in enumerate(deduped_claims, start=1):
        pending_claims.append(
            PendingClaim(
                id=f"C{index}",
                text=claim.text,
                source_ids=claim.source_ids,
            )
        )

    checked_claims: list[FactCheckedClaim] = []

    verifiable_claims: list[PendingClaim] = []

    for claim in pending_claims:
        if not claim.source_ids:
            checked_claims.append(
                FactCheckedClaim(
                    id=claim.id,
                    text=claim.text,
                    source_ids=claim.source_ids,
                    verdict=Verdict.UNSUPPORTED,
                    reason="Claim has no valid source citation.",
                    quote=None,
                )
            )
        else:
            verifiable_claims.append(claim)

    verification_failures = 0
    batch_sleep_seconds = float(os.getenv("FACT_CHECK_BATCH_SLEEP_SECONDS", "1.0"))

    for index in range(0, len(verifiable_claims), batch_size):
        batch = verifiable_claims[index : index + batch_size]

        batch_checked, failures = verify_claim_batch(
            claims=batch,
            sources_by_id=sources_by_id,
            provider=provider,
        )

        checked_claims.extend(batch_checked)
        verification_failures += failures

        if index + batch_size < len(verifiable_claims) and batch_sleep_seconds > 0:
            time.sleep(batch_sleep_seconds)

    checked_claims.sort(
        key=lambda claim: int(claim.id[1:])
        if claim.id.startswith("C") and claim.id[1:].isdigit()
        else 10**9
    )

    total_claims = len(checked_claims)

    supported = sum(
        1 for claim in checked_claims if claim.verdict == Verdict.SUPPORTED
    )

    contradicted = sum(
        1 for claim in checked_claims if claim.verdict == Verdict.CONTRADICTED
    )

    unsupported = sum(
        1 for claim in checked_claims if claim.verdict == Verdict.UNSUPPORTED
    )

    unsupported_rate = round(unsupported / total_claims, 4) if total_claims else 0.0
    contradicted_rate = round(contradicted / total_claims, 4) if total_claims else 0.0

    return FactCheckReport(
        topic=topic,
        platform=platform,
        total_claims=total_claims,
        supported=supported,
        contradicted=contradicted,
        unsupported=unsupported,
        unsupported_rate=unsupported_rate,
        contradicted_rate=contradicted_rate,
        claims_truncated=claims_truncated,
        extraction_failures=extraction_failures,
        verification_failures=verification_failures,
        claims=checked_claims,
    )