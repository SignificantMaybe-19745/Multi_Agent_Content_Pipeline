"""Freeze research output per topic so every pipeline config sees identical evidence.

Usage:
    python -m scripts.build_fixtures --topics-file data/topics.txt
    python -m scripts.build_fixtures --topic "How vector databases work" --force
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from langfuse import get_client

from agents.llm import get_provider
from graph.config import DEFAULT_FIXTURE_DIR, PipelineConfig
from graph.fixtures import FixtureMetadata, TopicFixture, fixture_path_for, save_fixture
from graph.metrics import usage_scope
from agents.researcher import run_research

logger = logging.getLogger(__name__)

TAVILY_MAX_RESULTS = 5


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Build frozen topic fixtures")
    parser.add_argument("--topics-file", default=None, help="File with one topic per line")
    parser.add_argument("--topic", action="append", help="Repeat for multiple topics")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--out-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--force", action="store_true", help="Overwrite existing fixtures")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    return parser.parse_args()


def read_topics(args: argparse.Namespace) -> list[str]:
    """Collect topics from --topic flags and --topics-file, de-duplicated."""
    topics: list[str] = list(args.topic or [])

    if args.topics_file:
        for line in Path(args.topics_file).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                topics.append(stripped)

    seen: set[str] = set()
    unique: list[str] = []
    for topic in topics:
        if topic not in seen:
            seen.add(topic)
            unique.append(topic)
    return unique


def build_one(topic: str, args: argparse.Namespace, config: PipelineConfig) -> TopicFixture:
    """Run the researcher once and capture its cost into fixture metadata."""
    start = time.perf_counter()

    with usage_scope() as collector:
        research = run_research(
            topic=topic,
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

    latency = time.perf_counter() - start
    has_usage = collector.saw_usage

    metadata = FixtureMetadata(
        provider=get_provider(config.provider),
        model=collector.models_seen[0] if collector.models_seen else "unknown",
        tavily_include_raw_content=True,
        tavily_max_results=TAVILY_MAX_RESULTS,
        raw_page_chars_cap=config.raw_page_chars_cap,
        research_prompt_tokens=collector.prompt_tokens if has_usage else None,
        research_completion_tokens=collector.completion_tokens if has_usage else None,
        research_total_tokens=collector.total_tokens if has_usage else None,
        research_latency_seconds=round(latency, 3),
    )

    return TopicFixture(
        topic=topic,
        queries=research.queries,
        sources=research.sources,
        research_brief=research.research_brief,
        metadata=metadata,
    )


def main() -> None:
    """Build fixtures for every requested topic."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    topics = read_topics(args)
    if not topics:
        raise SystemExit("No topics given. Use --topic or --topics-file.")

    overrides: dict[str, object] = {}
    if args.provider:
        overrides["provider"] = args.provider
    if args.max_sources is not None:
        overrides["max_sources"] = args.max_sources
    if args.max_queries is not None:
        overrides["research_max_queries"] = args.max_queries
    config = PipelineConfig(**overrides)

    failures: list[str] = []

    for topic in topics:
        path = fixture_path_for(args.out_dir, topic)

        if path.exists() and not args.force:
            print(f"SKIP (exists): {path}")
            continue

        print(f"\nBUILDING: {topic}")
        try:
            fixture = build_one(topic, args, config)
            save_fixture(path, fixture)
            lengths = sorted(len(s.full_text) for s in fixture.sources)
            print(f"  saved {path}")
            print(f"  sources: {len(fixture.sources)} full_text lengths: {lengths}")
            print(f"  research tokens: {fixture.metadata.research_total_tokens}")
        except Exception as exc:
            logger.exception("fixture build failed for %s", topic)
            print(f"  FAILED: {exc}")
            failures.append(topic)

    get_client().flush()

    if failures:
        print(f"\nFailed topics: {failures}")
        raise SystemExit(1)

    print("\nFixture build complete.")


if __name__ == "__main__":
    main()