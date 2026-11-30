"""LangGraph wiring for the multi-agent content pipeline."""

from __future__ import annotations

import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from graph.config import PipelineConfig
from graph.nodes import (
    EDITOR_NODE,
    FACT_CHECKER_NODE,
    FINALIZE_NODE,
    RESEARCHER_NODE,
    ROUTER_NODE,
    WRITER_NODE,
    editor_node,
    fact_checker_node,
    finalize_node,
    researcher_node,
    router_node,
    writer_node,
)
from graph.state import PipelineState

logger = logging.getLogger(__name__)

RECURSION_LIMIT_BASE: int = 12
RECURSION_LIMIT_PER_ROUND: int = 6


def route_from_router(state: PipelineState) -> Literal["revise", "end"]:
    """Map the router node's recorded action onto a graph edge."""
    if state.router_action == "revise":
        return "revise"
    return "end"


def recursion_limit_for(config: PipelineConfig) -> int:
    """Compute a safe recursion limit from the configured round cap."""
    return RECURSION_LIMIT_BASE + RECURSION_LIMIT_PER_ROUND * config.max_rounds


def build_graph(config: PipelineConfig) -> CompiledStateGraph:
    """Compile the pipeline graph for a given configuration.

    Topology:
        START -> researcher (if enabled) -> writer
        writer -> enabled evaluators (fan-out)
        evaluators -> router (fan-in)
        router -> writer (revise) | finalize -> END
    """
    builder = StateGraph(PipelineState)

    if config.enable_researcher:
        builder.add_node(RESEARCHER_NODE, researcher_node)

    builder.add_node(WRITER_NODE, writer_node)

    if config.enable_editor:
        builder.add_node(EDITOR_NODE, editor_node)

    if config.enable_fact_checker:
        builder.add_node(FACT_CHECKER_NODE, fact_checker_node)

    builder.add_node(ROUTER_NODE, router_node)
    builder.add_node(FINALIZE_NODE, finalize_node)

    entry_node = RESEARCHER_NODE if config.enable_researcher else WRITER_NODE
    builder.add_edge(START, entry_node)

    if config.enable_researcher:
        builder.add_edge(RESEARCHER_NODE, WRITER_NODE)

    evaluators = config.evaluator_nodes

    if not evaluators:
        builder.add_edge(WRITER_NODE, ROUTER_NODE)
    else:
        for evaluator in evaluators:
            builder.add_edge(WRITER_NODE, evaluator)

        if len(evaluators) == 1:
            builder.add_edge(evaluators[0], ROUTER_NODE)
        else:
            builder.add_edge(evaluators, ROUTER_NODE)

    builder.add_conditional_edges(
        ROUTER_NODE,
        route_from_router,
        {"revise": WRITER_NODE, "end": FINALIZE_NODE},
    )
    builder.add_edge(FINALIZE_NODE, END)

    graph = builder.compile()

    logger.debug(
        "Compiled graph config=%s nodes=%s",
        config.config_name,
        [RESEARCHER_NODE, WRITER_NODE, *evaluators, ROUTER_NODE, FINALIZE_NODE],
    )

    return graph