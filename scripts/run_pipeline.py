"""Run the multi-agent content pipeline for one topic and save a full result."""

from __future__ import annotations

import argparse
import logging
import time
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langfuse import get_client
from pydantic import BaseModel, Field

from agents.llm import get_langfuse_handler
from graph.builder import build_graph, recursion_limit_for
from graph.config import PRESET_NAMES, PipelineConfig, get_config
from graph.metrics import NodeFailure, NodeMetric, RunMetrics, aggregate_metrics
from graph.selection import RoundSnapshot
from graph.state import (
    Claim,
    EditorFeedback,
    HistoryEvent,
    PipelineState,
    Platform,
    Source,
)
from graph.fixtures import fixture_path_for

logger = logging.getLogger(__name__)

DEFAULT_OUT: str = "data/runs/pipeline.jsonl"
DEFAULT_PLATFORM: str = "linkedin"
DEFAULT_CONFIG: str = "F"
GRAPH_FAILURE_AGENT: str = "graph"

CLAIM_TEXT_WIDTH: int = 58
REASON_WIDTH: int = 44
AGENT_WIDTH: int = 14
SEPARATOR: str = "-" * 100


class PipelineRunResult(BaseModel):
    """Full persisted record of one pipeline run."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    topic: str
    platform: str
    config: PipelineConfig
    status: str
    router_reason: str | None
    rounds_used: int
    selected_round: int | None
    final_draft: str
    last_round_draft: str | None
    sources: list[Source]
    claims: list[Claim]
    editor_feedback: EditorFeedback | None
    unsupported_rate: float | None
    contradicted_rate: float | None
    fact_check_coverage: float | None
    verification_error_claims: int
    quote_failures: int = 0
    uncited_sentence_count: int
    history: list[HistoryEvent]
    round_snapshots: list[RoundSnapshot]
    warnings: list[str]
    failures: list[NodeFailure]
    metrics: RunMetrics
    node_metrics: list[NodeMetric]
    wall_clock_seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the content pipeline")
    parser.add_argument("--topic", required=True)
    parser.add_argument(
        "--platform",
        choices=[platform.value for platform in Platform],
        default=DEFAULT_PLATFORM,
    )
    parser.add_argument("--evidence-mode", choices=["passages", "excerpt"], default=None)
    parser.add_argument("--config", choices=list(PRESET_NAMES), default=DEFAULT_CONFIG)
    parser.add_argument("--provider", choices=["groq", "gemini","nvidia","cheapllm"], default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--fixture", default=None, help="Path to a frozen topic fixture")
    parser.add_argument(
        "--fixture-dir",
        default=None,
        help="Directory to resolve <slug>.json by topic; used only if --fixture is absent",
    )
    return parser.parse_args()


def _build_config(args: argparse.Namespace) -> PipelineConfig:
    """Resolve the named preset with provider and fixture overrides."""
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["provider"] = args.provider

    fixture_path: str | None = args.fixture
    if fixture_path is None and args.fixture_dir:
        candidate = fixture_path_for(args.fixture_dir, args.topic)
        if candidate.exists():
            fixture_path = str(candidate)
        else:
            logger.info("No fixture at %s; running live research", candidate)

    overrides["fixture_path"] = fixture_path

    if args.evidence_mode:
        overrides["evidence_mode"] = args.evidence_mode
    return get_config(args.config, **overrides)


def _truncate(text: str, width: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= width:
        return cleaned
    return cleaned[: width - 3] + "..."


def _set_trace_attributes(client: Any, run_name: str, config: PipelineConfig, topic: str) -> None:
    update = getattr(client, "update_current_trace", None)
    if update is None:
        logger.debug("Langfuse client has no update_current_trace; skipping attributes.")
        return
    try:
        update(
            name=run_name,
            tags=[config.config_name],
            metadata={"topic": topic, "config_name": config.config_name},
        )
    except Exception as exc:
        logger.debug("Could not set Langfuse trace attributes: %s", exc)


def _invoke_graph(
    graph: Any,
    initial_state: PipelineState,
    config: PipelineConfig,
    topic: str,
) -> PipelineState:
    handler = get_langfuse_handler()
    run_name = f"pipeline.{config.config_name}"

    invocation_config: dict[str, Any] = {
        "callbacks": [handler],
        "run_name": run_name,
        "tags": [config.config_name],
        "metadata": {"topic": topic, "config_name": config.config_name},
        "recursion_limit": recursion_limit_for(config),
    }

    payload = initial_state.model_dump()
    client = get_client()
    start_span = getattr(client, "start_as_current_span", None)

    if start_span is None:
        logger.debug("Langfuse client has no start_as_current_span; invoking without parent span.")
        raw = graph.invoke(payload, config=invocation_config)
        return PipelineState.model_validate(raw)

    with start_span(name=run_name, input={"topic": topic, "config_name": config.config_name}):
        _set_trace_attributes(client, run_name, config, topic)
        raw = graph.invoke(payload, config=invocation_config)

    return PipelineState.model_validate(raw)


def _failed_state(topic: str, platform: str, config: PipelineConfig, exc: Exception) -> PipelineState:
    return PipelineState(
        topic=topic,
        platform=Platform(platform),
        config=config,
        status="failed",
        failures=[
            NodeFailure(
                agent=GRAPH_FAILURE_AGENT,
                round=0,
                error=str(exc),
                error_type=type(exc).__name__,
            )
        ],
    )


def _print_draft(result: PipelineRunResult) -> None:
    print("\n" + SEPARATOR)
    print(f"FINAL DRAFT (selected round {result.selected_round} of {result.rounds_used})")
    print(SEPARATOR)
    print(result.final_draft or "(empty)")


def _print_claims(result: PipelineRunResult) -> None:
    print("\n" + SEPARATOR)
    print("CLAIM VERDICTS (selected round)")
    print(SEPARATOR)

    if not result.claims:
        print("No claims (fact-checker disabled or no draft).")
        return

    print(f"{'ID':<5} {'VERDICT':<13} {'SOURCES':<14} {'CLAIM':<{CLAIM_TEXT_WIDTH}} REASON")
    print(SEPARATOR)

    for claim in result.claims:
        verdict = claim.verdict.value if claim.verdict else "UNKNOWN"
        sources = ",".join(claim.source_ids) if claim.source_ids else "NONE"
        print(
            f"{claim.id:<5} {verdict:<13} {_truncate(sources, 14):<14} "
            f"{_truncate(claim.text, CLAIM_TEXT_WIDTH):<{CLAIM_TEXT_WIDTH}} "
            f"{_truncate(claim.reason or '', REASON_WIDTH)}"
        )

    print(
        f"\nunsupported_rate={result.unsupported_rate} "
        f"contradicted_rate={result.contradicted_rate} "
        f"coverage={result.fact_check_coverage} "
        f"quote_failures={result.quote_failures} "
        f"verification_error_claims={result.verification_error_claims} "
        f"uncited_sentences={result.uncited_sentence_count}"
    )


def _print_history(result: PipelineRunResult) -> None:
    print("\n" + SEPARATOR)
    print("ROUTER DECISION HISTORY")
    print(SEPARATOR)

    router_events = [event for event in result.history if event.node == "router"]
    if not router_events:
        print("No router decisions recorded.")
    else:
        for event in router_events:
            print(
                f"round={event.round} decision={event.decision} reason={event.reason} "
                f"supported={event.supported_count} unsupported={event.unsupported_count} "
                f"contradicted={event.contradicted_count} editor_score={event.editor_score} "
                f"improvement={event.score_improvement}"
            )

    if result.round_snapshots:
        print("\nROUND SNAPSHOTS")
        for snap in result.round_snapshots:
            marker = " <-- selected" if snap.round == result.selected_round else ""
            print(
                f"round={snap.round} contradicted={snap.contradicted_count} "
                f"unsupported={snap.unsupported_count} uncited={snap.uncited_count} "
                f"score={snap.editor_score}{marker} coverage={snap.coverage}{marker}"
            )

    if result.warnings:
        print("\nWARNINGS")
        for warning in result.warnings:
            print(f"- {warning}")

    if result.failures:
        print("\nFAILURES")
        for failure in result.failures:
            print(
                f"- agent={failure.agent} round={failure.round} "
                f"type={failure.error_type} error={failure.error}"
            )


def _print_metrics(result: PipelineRunResult) -> None:
    metrics = result.metrics
    print("\n" + SEPARATOR)
    print("METRICS SUMMARY")
    print(SEPARATOR)
    print(f"config:             {result.config.config_name}")
    print(f"fixture:            {result.config.fixture_path or 'live research'}")
    print(f"status:             {result.status}")
    print(f"router_reason:      {result.router_reason}")
    print(f"rounds_used:        {result.rounds_used}")
    print(f"selected_round:     {result.selected_round}")
    print(f"wall_clock_seconds: {result.wall_clock_seconds}")
    print(f"total_tokens:       {metrics.total_tokens}")
    print(f"prompt_tokens:      {metrics.total_prompt_tokens}")
    print(f"completion_tokens:  {metrics.total_completion_tokens}")
    print(f"node_latency_sum:   {metrics.total_latency_seconds}")
    print(f"estimated_cost_usd: {metrics.estimated_cost_usd}")
    print(f"tokens_available:   {metrics.tokens_available}")
    print(f"models_used:        {', '.join(metrics.models_used) or 'unknown'}")

    print("\nPER-AGENT BREAKDOWN")
    print(f"{'AGENT':<{AGENT_WIDTH}} {'CALLS':<6} {'TOKENS':<8} {'LATENCY':<10} {'COST_USD':<10} TOKENS_OK")
    for agent, bucket in sorted(metrics.per_agent.items()):
        print(
            f"{agent:<{AGENT_WIDTH}} {bucket.calls:<6} {bucket.total_tokens:<8} "
            f"{round(bucket.latency_seconds, 3):<10} {bucket.estimated_cost_usd:<10} "
            f"{bucket.tokens_available}"
        )


def print_result(result: PipelineRunResult) -> None:
    _print_draft(result)
    _print_claims(result)
    _print_history(result)
    _print_metrics(result)


def append_jsonl(path: str, result: PipelineRunResult) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        existing = out_path.read_text(encoding="utf-8").splitlines()
        if existing:
            last = json.loads(existing[-1])
            prior_mode = last.get("config", {}).get("evidence_mode")
            if prior_mode and prior_mode != result.config.evidence_mode:
                logger.warning(
                    "appending %s mode to %s which last held %s mode",
                    result.config.evidence_mode, path, prior_mode,
                )
    with open(out_path, "a", encoding="utf-8") as handle:
        handle.write(result.model_dump_json() + "\n")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = parse_args()
    config = _build_config(args)
    graph = build_graph(config)

    initial_state = PipelineState(
        topic=args.topic,
        platform=Platform(args.platform),
        config=config,
    )

    start = time.perf_counter()
    try:
        final_state = _invoke_graph(graph, initial_state, config, args.topic)
    except Exception as exc:
        logger.exception("Graph invocation failed")
        final_state = _failed_state(args.topic, args.platform, config, exc)
    wall_clock_seconds = round(time.perf_counter() - start, 3)

    result = PipelineRunResult(
        topic=final_state.topic,
        platform=(
            final_state.platform.value
            if hasattr(final_state.platform, "value")
            else str(final_state.platform)
        ),
        config=final_state.config,
        status=final_state.status,
        router_reason=final_state.router_reason,
        rounds_used=final_state.round,
        selected_round=final_state.selected_round,
        final_draft=final_state.draft or "",
        last_round_draft=final_state.last_round_draft,
        sources=final_state.sources,
        claims=final_state.claims,
        editor_feedback=final_state.editor_feedback,
        unsupported_rate=final_state.unsupported_rate,
        contradicted_rate=final_state.contradicted_rate,
        fact_check_coverage=final_state.fact_check_coverage,
        verification_error_claims=final_state.verification_error_claims,
        quote_failures=final_state.quote_failures,
        uncited_sentence_count=final_state.uncited_sentence_count,
        history=final_state.history,
        round_snapshots=final_state.round_snapshots,
        warnings=final_state.warnings,
        failures=final_state.failures,
        metrics=aggregate_metrics(final_state.metrics, final_state.round),
        node_metrics=final_state.metrics,
        wall_clock_seconds=wall_clock_seconds,
    )

    print_result(result)
    append_jsonl(args.out, result)
    print(f"\nSaved to {args.out}")

    get_client().flush()
    print("Langfuse flushed.")

    if result.status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()