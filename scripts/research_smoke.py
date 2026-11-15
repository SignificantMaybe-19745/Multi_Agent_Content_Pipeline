from __future__ import annotations

import argparse
from pathlib import Path

from langfuse import get_client

from agents.researcher import ResearchOutput, run_research


DEFAULT_TOPICS = [
    "Why AI agents need evaluation loops",
    "How vector databases work",
    "Why LLM hallucinations are an evaluation problem",
    "RAG vs fine-tuning",
    "Using LLM judges to evaluate AI outputs",
]


def append_jsonl(path: str, output: ResearchOutput) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "a", encoding="utf-8") as f:
        f.write(output.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Researcher agent smoke test")

    parser.add_argument(
        "--topic",
        action="append",
        help="Topic to research. Repeat this flag to run multiple topics.",
    )

    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        default=None,
        help="LLM provider. If omitted, uses PROVIDER from .env.",
    )

    parser.add_argument(
        "--max-queries",
        type=int,
        default=5,
        help="Maximum number of search queries to generate.",
    )

    parser.add_argument(
        "--max-sources",
        type=int,
        default=10,
        help="Maximum number sources to collect.",
    )

    parser.add_argument(
        "--out",
        type=str,
        default="data/runs/research.jsonl",
        help="Output JSONL file.",
    )

    args = parser.parse_args()

    topics = args.topic if args.topic else DEFAULT_TOPICS
    failures = []

    for topic in topics:
        print(f"\n=== Researching: {topic} ===")

        try:
            output = run_research(
                topic=topic,
                provider=args.provider,
                max_queries=args.max_queries,
                max_sources=args.max_sources,
            )

            print(f"Queries used: {len(output.queries)}")
            for query in output.queries:
                print(f"- {query}")

            print(f"\nSources found: {len(output.sources)}")

            if len(output.sources) < 5:
                print("WARNING: fewer than 5 sources found.")

            for source in output.sources:
                print(f"{source.id}: {source.title[:80]} | {source.url}")

            print("\nResearch brief preview:")
            print(output.research_brief[:1000])

            append_jsonl(args.out, output)

        except Exception as exc:
            print(f"FAILED: {topic}")
            print(exc)
            failures.append(topic)

    get_client().flush()

    if failures:
        print(f"\nFailed topics: {failures}")
        raise SystemExit(1)

    print("\nResearch smoke complete.")
    print("Check Langfuse traces and data/runs/research.jsonl.")


if __name__ == "__main__":
    main()