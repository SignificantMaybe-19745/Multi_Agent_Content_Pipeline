"""LangGraph node functions for the multi-agent content pipeline.

Each node records metrics, catches its own exceptions, and returns a partial
state update. Routing is delegated to graph.router.decide_route (pure).
A finalize node ships the best round's draft together with its own verdicts.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Final

from langchain_core.messages import HumanMessage, SystemMessage

from agents.citations import extract_cited_ids, find_uncited_sentences
from agents.editor import run_editor
from agents.fact_checker import is_verification_error, run_fact_check
from agents.llm import invoke_llm_with_fallback
from agents.researcher import run_research
from agents.writer import (
    FlaggedClaim,
    WriterInput,
    build_revision_messages,
    write_draft,
)
from graph.config import PipelineConfig
from graph.metrics import (
    NodeFailure,
    UsageCollectorCallback,
    build_node_metric,
    usage_scope,
)
from graph.router import (
    count_claim_verdicts,
    current_editor_score,
    decide_route,
    to_history_event,
)
from graph.selection import RoundSnapshot, select_best_snapshot
from graph.state import Claim, EditorFeedback, HistoryEvent, PipelineState, Verdict
from graph.fixtures import load_fixture, slugify
from graph.metrics import NodeMetric

logger = logging.getLogger(__name__)


RESEARCHER_NODE: Final[str] = "researcher"
WRITER_NODE: Final[str] = "writer"
EDITOR_NODE: Final[str] = "editor"
FACT_CHECKER_NODE: Final[str] = "fact_checker"
ROUTER_NODE: Final[str] = "router"
FINALIZE_NODE: Final[str] = "finalize"

DEFAULT_PROVIDER: Final[str] = "groq"
UNKNOWN_MODEL: Final[str] = "unknown"

REVISION_TEMPERATURE: Final[float] = 0.2
UNGROUNDED_TEMPERATURE: Final[float] = 0.4

MIN_EXPECTED_SOURCES: Final[int] = 3
TRUNCATION_MIN_KEEP_RATIO: Final[float] = 0.5
MIN_FACT_CHECK_COVERAGE: Final[float] = 0.8
RESEARCHER_ORIGIN_NODE: Final[str] = "researcher_origin"

UNGROUNDED_LINKEDIN_PROMPT: Final[str] = """You are a senior LinkedIn ghostwriter.

Write an information-dense post.

Rules:
- No fluff.
- No generic motivational filler.
- Short paragraphs.
- Strong first-line hook.
- Concrete mechanisms or examples.
- Do NOT use [Sx] citation tags: no sources are available in this configuration.
"""

UNGROUNDED_MEDIUM_PROMPT: Final[str] = """You are a senior technical writer for Medium.

Write a thorough, well-structured article.

Rules:
- No filler.
- Clear section headings.
- Concrete explanations and examples.
- Analytical depth.
- Do NOT use [Sx] citation tags: no sources are available in this configuration.
"""

UNGROUNDED_REVISION_SYSTEM_PROMPT: Final[str] = """You are a senior content writer revising an existing draft.

You must REVISE the provided draft, not rewrite it from scratch.

Rules:
- Preserve the draft's structure and valid content where possible.
- Address the editor's must_fix items and suggestions.
- Improve clarity, density, structure, and platform tone.
- Do NOT use [Sx] citation tags: no sources are available in this configuration.
- Output only the revised draft text.
"""


def _resolve_provider(config: PipelineConfig) -> str:
    return (config.provider or os.getenv("PROVIDER", DEFAULT_PROVIDER)).lower().strip()


def _model_hint(provider: str) -> str:
    env_by_provider = {
        "groq": "GROQ_MODEL",
        "gemini": "GEMINI_MODEL",
        "nvidia": "NVIDIA_MODEL",
        "deepseek": "DEEPSEEK_MODEL",
        "cheapllm": "CHEAPLLM_MODEL",
    }
    env_var = env_by_provider.get(provider)
    if env_var:
        return os.getenv(env_var, UNKNOWN_MODEL).strip() or UNKNOWN_MODEL
    return UNKNOWN_MODEL


def _platform_value(state: PipelineState) -> str:
    platform = state.platform
    return platform.value if hasattr(platform, "value") else str(platform)


def _already_failed(state: PipelineState) -> bool:
    return bool(state.failures)


def _failure(agent: str, round_number: int, exc: Exception) -> NodeFailure:
    return NodeFailure(
        agent=agent,
        round=round_number,
        error=str(exc),
        error_type=type(exc).__name__,
    )


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(str(chunk) for chunk in content).strip()
    return str(content).strip()


def _invalid_citations(draft: str, sources: list[Any]) -> list[str]:
    valid = {source.id for source in sources}
    return [sid for sid in extract_cited_ids(draft) if sid not in valid]


def _enforce_draft_cap(draft: str, max_chars: int) -> tuple[str, bool]:
    if len(draft) <= max_chars:
        return draft, False
    truncated = draft[:max_chars]
    boundary = max(truncated.rfind("\n"), truncated.rfind(". "))
    min_keep = int(max_chars * TRUNCATION_MIN_KEEP_RATIO)
    if boundary > min_keep:
        truncated = truncated[: boundary + 1]
    return truncated.rstrip(), True


def _claim_from_fact_checked(claim: Any) -> Claim:
    return Claim(
        id=claim.id,
        text=claim.text,
        source_ids=list(claim.source_ids),
        verdict=claim.verdict,
        reason=claim.reason,
        quote=claim.quote,
    )


def _count_verification_errors(claims: list[Claim]) -> int:
    """Count claims whose reason records a verification infrastructure error."""
    return sum(1 for claim in claims if is_verification_error(claim.reason))


_EXPANSION_MARKERS: Final[tuple[str, ...]] = (
    "add ", "include ", "expand", "insert", "introduce",
    "additional", "more detail", "elaborate", "consider a brief",
)


def _editor_notes(state: PipelineState) -> list[str]:
    """Editor notes for revision, excluding requests to add content.

    Expansion requests conflict with grounding: new prose arrives uncited, so
    fixing N claims while adding N+M sentences makes the draft worse.
    """
    if state.editor_feedback is None:
        return []
    notes = list(state.editor_feedback.must_fix) + list(state.editor_feedback.suggestions)
    if not state.sources:
        return notes
    return [n for n in notes if not any(m in n.lower() for m in _EXPANSION_MARKERS)]


def _flagged_claims(state: PipelineState) -> list[FlaggedClaim]:
    """Build the revision work list: bad verdicts + uncited factual sentences."""
    flagged: list[FlaggedClaim] = []

    for claim in state.claims:
        if claim.verdict in (Verdict.CONTRADICTED, Verdict.UNSUPPORTED):
            flagged.append(
                FlaggedClaim(
                    claim_id=claim.id,
                    text=claim.text,
                    verdict=claim.verdict.value,
                    reason=claim.reason or "",
                    source_ids=list(claim.source_ids),
                )
            )

    for index, sentence in enumerate(find_uncited_sentences(state.draft or ""), start=1):
        flagged.append(
            FlaggedClaim(
                claim_id=f"U{index}",
                text=sentence,
                verdict="UNCITED",
                reason="Sentence has no [S#] citation.",
                source_ids=[],
            )
        )

    return flagged


def _format_feedback(state: PipelineState) -> str:
    """Render feedback for the ungrounded revision path (config B)."""
    sections: list[str] = []

    if state.editor_feedback is not None:
        feedback = state.editor_feedback
        scores = feedback.scores
        sections.append(
            "Editor feedback:\n"
            f"  clarity={scores.clarity} density={scores.density} "
            f"structure={scores.structure} tone_fit={scores.tone_fit} "
            f"overall={feedback.overall_score}\n"
            "  must_fix:\n"
            + "\n".join(f"    - {item}" for item in feedback.must_fix)
            + "\n  suggestions:\n"
            + "\n".join(f"    - {item}" for item in feedback.suggestions)
        )

    return "\n\n".join(sections) if sections else "No specific feedback available."


def _invoke_direct(
    state: PipelineState,
    config: PipelineConfig,
    messages: list[Any],
    run_name: str,
    temperature: float,
    collector: UsageCollectorCallback,
) -> str:
    """Direct writer call, using the same resilience path as every other agent.

    Token capture happens via the ContextVar hook inside usage_scope(), so the
    collector argument is kept for call-site compatibility only.
    """
    response, _model = invoke_llm_with_fallback(
        messages=messages,
        provider=config.provider,
        temperature=temperature,
        run_name=run_name,
    )
    return _response_text(response)


def _ungrounded_messages(state: PipelineState) -> list[Any]:
    platform = _platform_value(state)
    is_revision = bool(state.draft)

    if is_revision:
        system_prompt = UNGROUNDED_REVISION_SYSTEM_PROMPT
        human = f"""Topic: {state.topic}
Platform: {platform}

Existing draft to revise:
{state.draft or ""}

Editor feedback:
{_format_feedback(state)}

Revise the existing draft now. Output only the revised draft.
"""
    else:
        system_prompt = (
            UNGROUNDED_LINKEDIN_PROMPT if platform == "linkedin" else UNGROUNDED_MEDIUM_PROMPT
        )
        human = f"""Topic: {state.topic}
Platform: {platform}

Write the post now.
"""

    return [SystemMessage(content=system_prompt), HumanMessage(content=human)]


def _writer_warning_event(round_number: int, reason: str, detail: str) -> HistoryEvent:
    return HistoryEvent(
        round=round_number,
        node=WRITER_NODE,
        decision="warning",
        reason=reason,
        detail=detail,
    )


def _round_snapshot(state: PipelineState) -> RoundSnapshot:
    supported, unsupported, contradicted = count_claim_verdicts(state)
    return RoundSnapshot(
        round=state.round,
        draft=state.draft or "",
        supported_count=supported,
        unsupported_count=unsupported,
        contradicted_count=contradicted,
        uncited_count=state.uncited_sentence_count,
        editor_score=current_editor_score(state),
        coverage=state.fact_check_coverage,
        claims=[claim.model_dump(mode="json") for claim in state.claims],
        editor_feedback=(
            state.editor_feedback.model_dump(mode="json") if state.editor_feedback else None
        ),
        unsupported_rate=state.unsupported_rate,
        contradicted_rate=state.contradicted_rate,
        verification_error_claims=state.verification_error_claims,
    )

def _research_from_fixture(
    state: PipelineState,
    config: PipelineConfig,
    provider: str,
    start: float,
) -> dict[str, Any]:
    """Load frozen evidence. No search calls, no LLM calls.

    Records two metrics: the cheap local load under 'researcher', and the
    fixture's original research cost under 'researcher_origin' so cost
    comparisons stay consistent across configs.
    """
    fixture = load_fixture(config.fixture_path or "")

    if slugify(fixture.topic) != slugify(state.topic):
        raise ValueError(
            f"Fixture topic {fixture.topic!r} does not match run topic {state.topic!r}."
        )

    load_metric = build_node_metric(
        agent=RESEARCHER_NODE,
        round_number=state.round,
        latency_seconds=time.perf_counter() - start,
        provider=provider,
        collector=None,
        model_hint=None,
        expects_llm=False,
    )

    meta = fixture.metadata
    origin_metric = NodeMetric(
        agent=RESEARCHER_ORIGIN_NODE,
        round=0,
        prompt_tokens=meta.research_prompt_tokens,
        completion_tokens=meta.research_completion_tokens,
        total_tokens=meta.research_total_tokens,
        latency_seconds=meta.research_latency_seconds,
        provider=meta.provider,
        model=meta.model,
        models_seen=[meta.model] if meta.model != "unknown" else [],
        llm_calls=0,
        tokens_available=meta.research_total_tokens is not None,
        expects_llm=False,
    )

    logger.info(
        "researcher loaded fixture %s (%d sources, 0 search calls, 0 LLM calls)",
        config.fixture_path,
        len(fixture.sources),
    )

    return {
        "sources": fixture.sources,
        "research_brief": fixture.research_brief,
        "metrics": [load_metric, origin_metric],
        "warnings": [f"researcher used fixture {config.fixture_path}"],
        "history": [
            HistoryEvent(
                round=state.round,
                node=RESEARCHER_NODE,
                decision="fixture_loaded",
                reason="frozen_evidence",
                detail=f"{len(fixture.sources)} sources from {config.fixture_path}",
            )
        ],
    }

def researcher_node(state: PipelineState) -> dict[str, Any]:
    """Populate sources and research_brief, from a fixture or live research."""
    if _already_failed(state):
        return {}

    config = state.config
    round_number = state.round
    provider = _resolve_provider(config)
    start = time.perf_counter()

    try:
        if config.fixture_path:
            return _research_from_fixture(state, config, provider, start)

        with usage_scope() as collector:
            research = run_research(
                topic=state.topic,
                provider=config.provider,
                max_queries=config.research_max_queries,
                max_sources=config.max_sources,
                evidence_mode=config.evidence_mode,
                passage_chars=config.passage_chars,
                brief_evidence_chars_per_source=config.brief_evidence_chars_per_source,
                brief_evidence_total_chars=config.brief_evidence_total_chars,
                raw_page_chars_cap=config.raw_page_chars_cap,
                use_trafilatura_fallback=config.use_trafilatura_fallback,
            )

        metric = build_node_metric(
            agent=RESEARCHER_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=collector,
            model_hint=_model_hint(provider),
        )

        sources = research.sources[: config.max_sources]
        warnings: list[str] = []
        history: list[HistoryEvent] = []

        if len(sources) < MIN_EXPECTED_SOURCES:
            detail = (
                f"researcher returned only {len(sources)} sources "
                f"(expected >= {MIN_EXPECTED_SOURCES})"
            )
            warnings.append(detail)
            history.append(
                HistoryEvent(
                    round=round_number,
                    node=RESEARCHER_NODE,
                    decision="warning",
                    reason="few_sources",
                    detail=detail,
                )
            )

        return {
            "sources": sources,
            "research_brief": research.research_brief,
            "metrics": [metric],
            "warnings": warnings,
            "history": history,
        }

    except Exception as exc:
        logger.exception("researcher_node failed")
        metric = build_node_metric(
            agent=RESEARCHER_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=None,
            model_hint=_model_hint(provider),
        )
        return {
            "failures": [_failure(RESEARCHER_NODE, round_number, exc)],
            "metrics": [metric],
            "status": "failed",
        }

def writer_node(state: PipelineState) -> dict[str, Any]:
    """Write or surgically revise the draft; enforce caps and citation hygiene."""
    if _already_failed(state):
        return {}

    config = state.config
    next_round = state.round + 1
    provider = _resolve_provider(config)
    start = time.perf_counter()

    try:
        with usage_scope() as collector:
            if state.sources:
                if state.draft:
                    draft = _invoke_direct(
                        state=state,
                        config=config,
                                                messages=build_revision_messages(
                            topic=state.topic,
                            platform=_platform_value(state),
                            current_draft=state.draft,
                            sources=state.sources,
                            flagged_claims=_flagged_claims(state),
                            editor_notes=_editor_notes(state),
                            evidence_mode=config.evidence_mode,
                            passage_chars=config.passage_chars,
                            evidence_chars_per_source=config.writer_evidence_chars_per_source,
                            evidence_total_chars=config.revision_evidence_total_chars,
                        ),
                        run_name="writer.revise",
                        temperature=REVISION_TEMPERATURE,
                        collector=collector,
                    )
                else:
                    output = write_draft(
                        writer_input=WriterInput(
                            topic=state.topic,
                            platform=_platform_value(state),
                            research_brief=state.research_brief or "",
                            sources=state.sources,
                        ),
                        provider=config.provider,
                        evidence_mode=config.evidence_mode,
                        passage_chars=config.passage_chars,
                        evidence_chars_per_source=config.writer_evidence_chars_per_source,
                        evidence_total_chars=config.writer_evidence_total_chars,
                    )
                    draft = output.draft
            else:
                draft = _invoke_direct(
                    state=state,
                    config=config,
                    messages=_ungrounded_messages(state),
                    run_name="writer.ungrounded.revise" if state.draft else "writer.ungrounded",
                    temperature=UNGROUNDED_TEMPERATURE,
                    collector=collector,
                )

        # An empty revision must never overwrite a good draft.
        empty_revision = False
        if not draft.strip():
            if state.draft:
                logger.warning("writer returned empty draft; keeping previous draft")
                draft = state.draft
                empty_revision = True
            else:
                raise RuntimeError("Writer returned an empty draft on the first pass.")

        metric = build_node_metric(
            agent=WRITER_NODE,
            round_number=next_round,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=collector,
            model_hint=_model_hint(provider),
        )

        draft, truncated = _enforce_draft_cap(draft, config.max_draft_chars)
        uncited = find_uncited_sentences(draft) if state.sources else []

        expanded_uncited = False
        if state.draft and state.sources and len(uncited) > state.uncited_sentence_count:
            logger.warning(
                "revision raised uncited sentences %d -> %d; keeping previous draft",
                state.uncited_sentence_count,
                len(uncited),
            )
            draft = state.draft
            uncited = find_uncited_sentences(draft)
            expanded_uncited = True

        invalid = _invalid_citations(draft, state.sources)

        warnings: list[str] = []
        history: list[HistoryEvent] = []

        if empty_revision:
            detail = "revision returned empty output; previous draft retained"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "empty_revision", detail))

        if expanded_uncited:
            detail = "revision added uncited sentences; previous draft retained"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "revision_expanded", detail))

        if truncated:
            detail = f"writer draft truncated to {config.max_draft_chars} chars"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "draft_truncated", detail))

        if invalid:
            detail = f"writer cited unknown source IDs: {', '.join(invalid)}"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "invalid_citations", detail))

        if state.sources and not extract_cited_ids(draft):
            detail = "writer produced a grounded draft with zero citations"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "zero_citations", detail))

        if uncited:
            detail = f"writer left {len(uncited)} uncited factual sentence(s)"
            warnings.append(detail)
            history.append(_writer_warning_event(next_round, "uncited_sentences", detail))

        return {
            "draft": draft,
            "round": next_round,
            "uncited_sentence_count": len(uncited),
            "metrics": [metric],
            "warnings": warnings,
            "history": history,
        }

    except Exception as exc:
        logger.exception("writer_node failed")
        metric = build_node_metric(
            agent=WRITER_NODE,
            round_number=next_round,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=None,
            model_hint=_model_hint(provider),
        )
        return {
            "failures": [_failure(WRITER_NODE, next_round, exc)],
            "metrics": [metric],
            "status": "failed",
        }


def editor_node(state: PipelineState) -> dict[str, Any]:
    """Run the editor agent; append exactly one score per successful round."""
    if _already_failed(state):
        return {}

    config = state.config
    round_number = state.round
    provider = _resolve_provider(config)
    start = time.perf_counter()

    try:
        with usage_scope() as collector:
            review = run_editor(
                topic=state.topic,
                platform=_platform_value(state),
                draft=state.draft or "",
                valid_source_ids={source.id for source in state.sources},
                provider=config.provider,
            )

        metric = build_node_metric(
            agent=EDITOR_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=collector,
            model_hint=_model_hint(provider),
        )

        feedback = review.feedback
        warnings: list[str] = []
        if not review.llm_used or review.failure_reason:
            warnings.append(
                f"editor fell back to heuristic: {review.failure_reason or 'llm_used=False'}"
            )

        return {
            "editor_feedback": feedback,
            "editor_score_history": [feedback.overall_score],
            "metrics": [metric],
            "warnings": warnings,
        }

    except Exception as exc:
        logger.exception("editor_node failed")
        metric = build_node_metric(
            agent=EDITOR_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=None,
            model_hint=_model_hint(provider),
        )
        return {
            "failures": [_failure(EDITOR_NODE, round_number, exc)],
            "metrics": [metric],
            "status": "failed",
        }


def fact_checker_node(state: PipelineState) -> dict[str, Any]:
    """Run the fact-checker; replace claims and rates each round."""
    if _already_failed(state):
        return {}

    config = state.config
    round_number = state.round
    provider = _resolve_provider(config)
    start = time.perf_counter()

    try:
        with usage_scope() as collector:
                        report = run_fact_check(
                topic=state.topic,
                platform=_platform_value(state),
                draft=state.draft or "",
                sources=state.sources,
                provider=config.provider,
                max_claims=config.max_claims,
                chunk_chars=config.chunk_chars,
                max_claims_per_chunk=config.max_claims_per_chunk,
                batch_size=config.fact_check_batch_size,
                extraction_mode=config.claim_extraction,
                prior_claims=state.claims,
                evidence_mode=config.evidence_mode,
                passage_chars=config.passage_chars,
                evidence_chars_per_claim=config.verifier_evidence_chars_per_claim,
                max_prompt_chars=config.max_prompt_chars,
                skip_recommendations=config.skip_recommendations,
            )
                        
        metric = build_node_metric(
            agent=FACT_CHECKER_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=collector,
            model_hint=_model_hint(provider),
        )

        claims = [_claim_from_fact_checked(claim) for claim in report.claims]
        error_claims = _count_verification_errors(claims)

        warnings: list[str] = []
        if report.extraction_failures:
            warnings.append(f"fact_checker extraction_failures={report.extraction_failures}")
        if report.verification_failures:
            warnings.append(f"fact_checker verification_failures={report.verification_failures}")
        if error_claims:
            warnings.append(
                f"fact_checker marked {error_claims} claim(s) UNSUPPORTED due to "
                "verification errors; treat unsupported_rate with caution"
            )
        if report.claims_truncated:
            warnings.append(
                f"fact_checker truncated claims at max_claims={config.max_claims}"
            )
        if report.coverage < MIN_FACT_CHECK_COVERAGE:
            warnings.append(
                f"fact_checker coverage={report.coverage:.2f}: some cited sources were never checked"
            )
        if report.reused_claims:
            logger.info(
                "fact_checker reused %d verdict(s) from the previous round",
                report.reused_claims,
            )
        if report.quote_failures:
            warnings.append(
                f"fact_checker could not verify {report.quote_failures} supporting quote(s); "
                "verdicts retained, quote discipline flagged"
            )

        return {
            "claims": claims,
            "unsupported_rate": report.unsupported_rate,
            "contradicted_rate": report.contradicted_rate,
            "fact_check_coverage": report.coverage,
            "verification_error_claims": error_claims,
            "quote_failures": report.quote_failures,
            "metrics": [metric],
            "warnings": warnings,
        }

    except Exception as exc:
        logger.exception("fact_checker_node failed")
        metric = build_node_metric(
            agent=FACT_CHECKER_NODE,
            round_number=round_number,
            latency_seconds=time.perf_counter() - start,
            provider=provider,
            collector=None,
            model_hint=_model_hint(provider),
        )
        return {
            "failures": [_failure(FACT_CHECKER_NODE, round_number, exc)],
            "metrics": [metric],
            "status": "failed",
        }


def router_node(state: PipelineState) -> dict[str, Any]:
    """Snapshot the round, then evaluate the pure router and log the decision."""
    config = state.config
    provider = _resolve_provider(config)
    start = time.perf_counter()

    snapshot = _round_snapshot(state)
    decision = decide_route(state, config)
    event = to_history_event(state, decision)

    metric = build_node_metric(
        agent=ROUTER_NODE,
        round_number=state.round,
        latency_seconds=time.perf_counter() - start,
        provider=provider,
        collector=None,
        model_hint=None,
        expects_llm=False,
    )

    logger.info(
        "router decision: action=%s reason=%s status=%s round=%s",
        decision.action,
        decision.reason,
        decision.status,
        state.round,
    )

    return {
        "router_action": decision.action,
        "router_reason": decision.reason,
        "status": decision.status,
        "history": [event],
        "round_snapshots": [snapshot],
        "metrics": [metric],
    }


def finalize_node(state: PipelineState) -> dict[str, Any]:
    """Ship the best round's draft together with that round's verdicts."""
    config = state.config
    provider = _resolve_provider(config)
    start = time.perf_counter()

    best = select_best_snapshot(state.round_snapshots)

    metric = build_node_metric(
        agent=FINALIZE_NODE,
        round_number=state.round,
        latency_seconds=time.perf_counter() - start,
        provider=provider,
        collector=None,
        model_hint=None,
        expects_llm=False,
    )

    if best is None:
        return {"metrics": [metric]}

    last_snapshot = max(state.round_snapshots, key=lambda snap: snap.round)

    claims = [Claim.model_validate(claim) for claim in best.claims]
    feedback = (
        EditorFeedback.model_validate(best.editor_feedback)
        if best.editor_feedback is not None
        else None
    )

    warnings: list[str] = []
    if best.round != state.round:
        warnings.append(
            f"selected round {best.round} over last round {state.round} (revision regressed)"
        )

    event = HistoryEvent(
        round=state.round,
        node=FINALIZE_NODE,
        decision="selected_round",
        reason=f"round_{best.round}",
        supported_count=best.supported_count,
        unsupported_count=best.unsupported_count,
        contradicted_count=best.contradicted_count,
        editor_score=best.editor_score,
        detail=f"selected round {best.round} of {state.round}",
    )

    return {
        "draft": best.draft,
        "claims": claims,
        "editor_feedback": feedback,
        "unsupported_rate": best.unsupported_rate,
        "contradicted_rate": best.contradicted_rate,
        "fact_check_coverage": best.coverage,
        "verification_error_claims": best.verification_error_claims,
        "uncited_sentence_count": best.uncited_count,
        "selected_round": best.round,
        "last_round_draft": last_snapshot.draft,
        "metrics": [metric],
        "history": [event],
        "warnings": warnings,
    }