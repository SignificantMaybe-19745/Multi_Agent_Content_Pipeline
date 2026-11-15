from __future__ import annotations

import argparse
from pathlib import Path

from langfuse import get_client

from agents.editor import EditorReview, run_editor
from agents.researcher import run_research
from agents.writer import WriterInput, write_draft


DEFAULT_TOPICS = [
    "How vector databases work",
]


def append_jsonl(path: str, review: EditorReview) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "a", encoding="utf-8") as f:
        f.write(review.model_dump_json() + "\n")


def print_review(review: EditorReview) -> None:
    print("\n" + "=" * 70)
    print("EDITOR REVIEW")
    print("=" * 70)

    print(f"Topic: {review.topic}")
    print(f"Platform: {review.platform}")
    print(f"LLM used: {review.llm_used}")

    if review.failure_reason:
        print(f"Failure reason: {review.failure_reason}")

    print("\nScores:")
    print(f"  clarity:   {review.feedback.scores.clarity}")
    print(f"  density:   {review.feedback.scores.density}")
    print(f"  structure: {review.feedback.scores.structure}")
    print(f"  tone_fit:  {review.feedback.scores.tone_fit}")
    print(f"  overall:   {review.feedback.overall_score}")

    print("\nMust fix:")
    for item in review.feedback.must_fix:
        print(f"- {item}")

    print("\nSuggestions:")
    for item in review.feedback.suggestions:
        print(f"- {item}")

    print("\nDiagnostics:")
    print(f"  word_count:                  {review.diagnostics.word_count}")
    print(f"  paragraph_count:             {review.diagnostics.paragraph_count}")
    print(f"  avg_paragraph_words:         {review.diagnostics.avg_paragraph_words}")
    print(f"  max_paragraph_words:         {review.diagnostics.max_paragraph_words}")
    print(f"  overlong_paragraph_count:    {review.diagnostics.overlong_paragraph_count}")
    print(f"  citation_count:              {review.diagnostics.citation_count}")
    print(f"  citation_density_per_100:    {review.diagnostics.citation_density_per_100_words}")
    print(f"  heading_count:               {review.diagnostics.heading_count}")
    print(f"  bullet_count:                {review.diagnostics.bullet_count}")
    print(f"  table_line_count:            {review.diagnostics.table_line_count}")
    print(f"  has_hook:                    {review.diagnostics.has_hook}")
    print(f"  has_takeaway:                {review.diagnostics.has_takeaway}")
    print(f"  fluff_phrase_count:          {review.diagnostics.fluff_phrase_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Editor agent smoke test")

    parser.add_argument(
        "--topic",
        action="append",
        help="Topic to run. Repeat flag for multiple topics.",
    )

    parser.add_argument(
        "--platform",
        choices=["linkedin", "medium"],
        default="linkedin",
    )

    parser.add_argument(
        "--provider",
        choices=["gemini", "groq"],
        default=None,
    )

    parser.add_argument(
        "--max-sources",
        type=int,
        default=8,
        help="Maximum sources collected by researcher.",
    )

    parser.add_argument(
        "--out",
        type=str,
        default="data/runs/editor.jsonl",
        help="Output JSONL file.",
    )

    args = parser.parse_args()

    topics = args.topic if args.topic else DEFAULT_TOPICS
    failures = []

    for topic in topics:
        print("\n" + "#" * 70)
        print(f"TOPIC: {topic}")
        print(f"PLATFORM: {args.platform}")
        print("#" * 70)

        try:
            print("\n[1/3] Running researcher...")

            research = run_research(
                topic=topic,
                provider=args.provider,
                max_sources=args.max_sources,
            )

            print(f"  Sources: {len(research.sources)}")

            print("\n[2/3] Running writer...")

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

            print(f"  Draft length: {len(writer_output.draft)} chars")

            print("\n[3/3] Running editor...")

            valid_source_ids = {source.id for source in research.sources}

            review = run_editor(
                topic=writer_output.topic,
                platform=writer_output.platform,
                draft=writer_output.draft,
                valid_source_ids=valid_source_ids,
                provider=args.provider,
            )

            print_review(review)

            append_jsonl(args.out, review)

        except Exception as exc:
            print(f"\nFAILED: {topic}")
            print(exc)
            failures.append(topic)

    get_client().flush()

    if failures:
        print(f"\nFailed topics: {failures}")
        raise SystemExit(1)

    print("\nEditor smoke complete.")
    print("Check Langfuse traces and data/runs/editor.jsonl.")


if __name__ == "__main__":
    main()