"""Offline metrics: per-node token/latency capture and run-level aggregation.

Token capture uses a ContextVar-registered LangChain callback so that LLM calls
made *inside* existing agents are observed without modifying those agents.
If the ContextVar hook is unavailable, tokens stay None and tokens_available is
False. Tokens are never estimated or fabricated.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final, Iterator, Sequence

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

TOKENS_PER_PRICE_UNIT: Final[int] = 1_000_000
UNKNOWN_MODEL: Final[str] = "unknown"
UNKNOWN_PROVIDER: Final[str] = "unknown"

# USD per 1M tokens. Fill these in from your provider's pricing page.
# Unknown models fall back to DEFAULT_PRICE, so cost is never silently wrong-by-guess.
DEFAULT_PRICE: Final[dict[str, float]] = {"input": 0.0, "output": 0.0}

PRICING: Final[dict[str, dict[str, float]]] = {
    "openai/gpt-oss-120b": {"input": 0.0, "output": 0.0},
    "openai/gpt-oss-20b": {"input": 0.0, "output": 0.0},
    "qwen/qwen3.8-27b": {"input": 0.0, "output": 0.0},
    "gpt-oss-120b": {"input": 0.0, "output": 0.0},
    "gpt-oss-20b": {"input": 0.0, "output": 0.0},
    "llama-3.3-70b-versatile": {"input": 0.0, "output": 0.0},
    "llama-3.1-8b-instant": {"input": 0.0, "output": 0.0},
    "gemini-1.5-flash": {"input": 0.0, "output": 0.0},
}


class NodeMetric(BaseModel):
    """One node execution's cost/latency record.

    Attributes:
        agent: Node name (researcher, writer, editor, fact_checker, router).
        round: Writer round this node ran in.
        prompt_tokens: Sum of input tokens across inner LLM calls, or None.
        completion_tokens: Sum of output tokens across inner LLM calls, or None.
        total_tokens: Sum of total tokens, or None.
        latency_seconds: Wall-clock duration of the node.
        provider: Provider label used for the node.
        model: Primary model observed (first seen), or "unknown".
        models_seen: All models observed, including fallbacks.
        llm_calls: Number of successful inner LLM calls.
        tokens_available: False when usage could not be observed.
        expects_llm: Whether this node is expected to make LLM calls.
    """

    agent: str
    round: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_seconds: float
    provider: str = UNKNOWN_PROVIDER
    model: str = UNKNOWN_MODEL
    models_seen: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    tokens_available: bool = False
    expects_llm: bool = True


class NodeFailure(BaseModel):
    """A node-level failure captured instead of crashing the run."""

    agent: str
    round: int
    error: str
    error_type: str


class AgentMetrics(BaseModel):
    """Aggregated metrics for one agent across all rounds."""

    agent: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    tokens_available: bool = True


class RunMetrics(BaseModel):
    """Run-level aggregate used for offline ablation analysis."""

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    rounds_used: int = 0
    node_calls: int = 0
    tokens_available: bool = False
    models_used: list[str] = Field(default_factory=list)
    per_agent: dict[str, AgentMetrics] = Field(default_factory=dict)


def _read_usage(message: Any) -> tuple[int, int, int] | None:
    """Read token usage from an AIMessage's usage_metadata, or None."""
    usage = getattr(message, "usage_metadata", None)
    if usage is None:
        return None

    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()

    if not isinstance(usage, dict):
        try:
            usage = dict(usage)
        except (TypeError, ValueError):
            return None

    prompt = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
    completion = usage.get("output_tokens") or usage.get("completion_tokens") or 0
    total = usage.get("total_tokens")

    if total is None:
        total = prompt + completion

    if not any((prompt, completion, total)):
        return None

    return int(prompt), int(completion), int(total)


def _read_model(message: Any, llm_output: dict[str, Any] | None) -> str | None:
    """Best-effort model name from message metadata or LLM output."""
    metadata = getattr(message, "response_metadata", None)
    if isinstance(metadata, dict):
        model = metadata.get("model_name") or metadata.get("model")
        if model:
            return str(model)

    if isinstance(llm_output, dict):
        model = llm_output.get("model_name") or llm_output.get("model")
        if model:
            return str(model)

    return None


class UsageCollectorCallback(BaseCallbackHandler):
    """Accumulates token usage and model names for every LLM call in a scope."""

    def __init__(self) -> None:
        """Initialise zeroed counters."""
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.llm_calls: int = 0
        self.models_seen: list[str] = []
        self.saw_usage: bool = False

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """Record usage from a completed LLM call. Never raises."""
        self.llm_calls += 1

        llm_output = getattr(response, "llm_output", None)
        if not isinstance(llm_output, dict):
            llm_output = None

        for generation_batch in getattr(response, "generations", None) or []:
            for generation in generation_batch:
                message = getattr(generation, "message", None)

                usage = _read_usage(message)
                if usage is not None:
                    prompt, completion, total = usage
                    self.prompt_tokens += prompt
                    self.completion_tokens += completion
                    self.total_tokens += total
                    self.saw_usage = True

                model = _read_model(message, llm_output)
                if model and model not in self.models_seen:
                    self.models_seen.append(model)

        if not self.saw_usage and llm_output:
            token_usage = llm_output.get("token_usage") or llm_output.get("usage")
            if isinstance(token_usage, dict):
                prompt = token_usage.get("prompt_tokens", 0) or 0
                completion = token_usage.get("completion_tokens", 0) or 0
                total = token_usage.get("total_tokens", prompt + completion) or 0
                if any((prompt, completion, total)):
                    self.prompt_tokens += int(prompt)
                    self.completion_tokens += int(completion)
                    self.total_tokens += int(total)
                    self.saw_usage = True


_USAGE_COLLECTOR: ContextVar[UsageCollectorCallback | None] = ContextVar(
    "pipeline_usage_collector", default=None
)

try:
    from langchain_core.tracers.context import register_configure_hook

    register_configure_hook(_USAGE_COLLECTOR, True)
    USAGE_HOOK_AVAILABLE: Final[bool] = True
except Exception as exc:  # pragma: no cover - depends on installed langchain-core
    USAGE_HOOK_AVAILABLE = False
    logger.warning(
        "langchain-core ContextVar callback hook unavailable (%s). "
        "Node token metrics will be None; see graph/metrics.py docstring.",
        exc,
    )


@contextmanager
def usage_scope() -> Iterator[UsageCollectorCallback]:
    """Collect token usage for all LLM calls made inside the block.

    Yields:
        A UsageCollectorCallback populated by inner LLM calls.
    """
    collector = UsageCollectorCallback()
    token = _USAGE_COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _USAGE_COLLECTOR.reset(token)


def build_node_metric(
    agent: str,
    round_number: int,
    latency_seconds: float,
    provider: str | None,
    collector: UsageCollectorCallback | None = None,
    model_hint: str | None = None,
    expects_llm: bool = True,
) -> NodeMetric:
    """Build a NodeMetric from a collector, tolerating missing usage data.

    Args:
        agent: Node name.
        round_number: Writer round the node ran in.
        latency_seconds: Measured node duration.
        provider: Provider label, or None for unknown.
        collector: Collector from usage_scope(), or None.
        model_hint: Fallback model label when none was observed.
        expects_llm: Whether this node is expected to make LLM calls.

    Returns:
        A NodeMetric with tokens_available set honestly.
    """
    models_seen = list(collector.models_seen) if collector else []
    model = models_seen[0] if models_seen else (model_hint or UNKNOWN_MODEL)

    has_usage = bool(collector and collector.saw_usage)

    return NodeMetric(
        agent=agent,
        round=round_number,
        prompt_tokens=collector.prompt_tokens if has_usage else None,
        completion_tokens=collector.completion_tokens if has_usage else None,
        total_tokens=collector.total_tokens if has_usage else None,
        latency_seconds=round(latency_seconds, 3),
        provider=provider or UNKNOWN_PROVIDER,
        model=model,
        models_seen=models_seen,
        llm_calls=collector.llm_calls if collector else 0,
        tokens_available=has_usage,
        expects_llm=expects_llm,
    )


def estimate_cost_usd(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float:
    """Estimate USD cost for one node using PRICING; unknown models cost 0.0."""
    price = PRICING.get(model, DEFAULT_PRICE)
    prompt = prompt_tokens or 0
    completion = completion_tokens or 0
    cost = (prompt * price["input"] + completion * price["output"]) / TOKENS_PER_PRICE_UNIT
    return round(cost, 6)


def aggregate_metrics(metrics: Sequence[NodeMetric], rounds_used: int) -> RunMetrics:
    """Aggregate node metrics into a run-level summary.

    Args:
        metrics: All NodeMetric records for the run.
        rounds_used: Number of completed writer rounds.

    Returns:
        RunMetrics with totals and a per-agent breakdown.
    """
    summary = RunMetrics(rounds_used=rounds_used, node_calls=len(metrics))

    if not metrics:
        return summary

    models_used: list[str] = []
    per_agent: dict[str, AgentMetrics] = {}
    llm_metrics = [metric for metric in metrics if metric.expects_llm]
    all_tokens_available = bool(llm_metrics)

    for metric in metrics:
        cost = estimate_cost_usd(
            metric.model, metric.prompt_tokens, metric.completion_tokens
        )

        summary.total_prompt_tokens += metric.prompt_tokens or 0
        summary.total_completion_tokens += metric.completion_tokens or 0
        summary.total_tokens += metric.total_tokens or 0
        summary.total_latency_seconds += metric.latency_seconds
        summary.estimated_cost_usd += cost

        if metric.expects_llm:
            all_tokens_available = all_tokens_available and metric.tokens_available

        for model in metric.models_seen or [metric.model]:
            if model != UNKNOWN_MODEL and model not in models_used:
                models_used.append(model)

        bucket = per_agent.setdefault(metric.agent, AgentMetrics(agent=metric.agent))
        bucket.calls += 1
        bucket.prompt_tokens += metric.prompt_tokens or 0
        bucket.completion_tokens += metric.completion_tokens or 0
        bucket.total_tokens += metric.total_tokens or 0
        bucket.latency_seconds += metric.latency_seconds
        bucket.estimated_cost_usd += cost
        bucket.tokens_available = bucket.tokens_available and metric.tokens_available

    summary.total_latency_seconds = round(summary.total_latency_seconds, 3)
    summary.estimated_cost_usd = round(summary.estimated_cost_usd, 6)
    summary.tokens_available = all_tokens_available
    summary.models_used = models_used
    summary.per_agent = per_agent

    return summary