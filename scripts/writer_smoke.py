from __future__ import annotations

import argparse
import json
from pathlib import Path

from langfuse import get_client

from agents.researcher import ResearchOutput, run_research
from agents.writer import WriterInput, WriterOutput, write_draft


DEFAULT_TOPICS = [
    "Why AI agents need evaluation loops",
    "How vector databases work",
    "Why LLM hallucinations are an evaluation problem",
]


def append_jsonl(path: str, output: WriterOutput) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(output.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Writer agent smoke test")
    parser.add_argument("--topic", action="append", help="Repeat for multiple topics")
    parser.add_argument("--platform", choices=["linkedin", "medium"], default="linkedin")
    parser.add_argument("--provider", choices=["gemini", "groq"], default=None)
    parser.add_argument("--max-sources", type=int, default=10)
    parser.add_argument("--research-out", default="data/runs/research.jsonl")
    parser.add_argument("--writer-out", default="data/runs/writer.jsonl")
    args = parser.parse_args()

    topics = args.topic if args.topic else DEFAULT_TOPICS
    failures = []

    for topic in topics:
        print(f"\n{'='*60}")
        print(f"TOPIC: {topic}")
        print(f"PLATFORM: {args.platform}")
        print(f"{'='*60}")

        try:
            # Step 1: Research
            print("\n[1/2] Running researcher...")
            research = run_research(
                topic=topic,
                provider=args.provider,
                max_sources=args.max_sources,
            )
            print(f"  Sources: {len(research.sources)}")
            print(f"  Queries: {len(research.queries)}")

            # Step 2: Write
            print("\n[2/2] Running writer...")
            writer_input = WriterInput(
                topic=topic,
                platform=args.platform,
                research_brief=research.research_brief,
                sources=research.sources,
            )

            writer_output = write_draft(
                writer_input=writer_input,
                provider=args.provider,
            )

            print(f"\n  Citations used: {writer_output.source_ids_used}")
            print(f"  Draft length: {len(writer_output.draft)} chars")
            print(f"\n--- DRAFT PREVIEW ---")
            print(writer_output.draft[:1500])
            print(f"--- END PREVIEW ---")

            append_jsonl(args.writer_out, writer_output)

        except Exception as exc:
            print(f"\nFAILED: {topic}")
            print(exc)
            failures.append(topic)

    get_client().flush()

    if failures:
        print(f"\nFailed topics: {failures}")
        raise SystemExit(1)

    print(f"\nWriter smoke complete. Check {args.writer_out} and Langfuse.")


if __name__ == "__main__":
    main()