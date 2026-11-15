from __future__ import annotations

import argparse
from pathlib import Path

from langfuse import get_client

from agents.fact_checker import FactCheckReport, run_fact_check
from agents.researcher import run_research
from agents.writer import WriterInput, write_draft


DEFAULT_TOPICS = [
    "Why AI agents need evaluation loops",
]


def append_jsonl(path: str, report: FactCheckReport) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "a", encoding="utf-8") as f:
        f.write(report.model_dump_json() + "\n")


def print_report(report: FactCheckReport) -> None:
    print("\n" + "=" * 70)
    print("FACT-CHECK REPORT")
    print("=" * 70)

    print(f"Topic: {report.topic}")
    print(f"Platform: {report.platform}")

    print("\nMetrics:")
    print(f"  total_claims:          {report.total_claims}")
    print(f"  supported:             {report.supported}")
    print(f"  contradicted:          {report.contradicted}")
    print(f"  unsupported:           {report.unsupported}")
    print(f"  unsupported_rate:      {report.unsupported_rate}")
    print(f"  contradicted_rate:     {report.contradicted_rate}")
    print(f"  claims_truncated:      {report.claims_truncated}")
    print(f"  extraction_failures:   {report.extraction_failures}")
    print(f"  verification_failures: {report.verification_failures}")

    if report.total_claims == 0:
        print("\nWARNING: No claims were extracted.")

    print("\nClaim verdicts:")

    for claim in report.claims:
        print("\n" + "-" * 70)
        print(f"{claim.id} [{claim.verdict.value}]")
        print(f"Claim: {claim.text}")
        print(f"Sources: {', '.join(claim.source_ids) if claim.source_ids else 'NONE'}")
        print(f"Reason: {claim.reason}")

        if claim.quote:
            print(f"Quote: {claim.quote}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fact-checker smoke test")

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
        "--max-claims",
        type=int,
        default=12,
        help="Maximum total claims to fact-check.",
    )

    parser.add_argument(
        "--max-claims-per-chunk",
        type=int,
        default=8,
        help="Maximum claims extracted per draft chunk.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of claims verified per LLM call.",
    )

    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=3000,
        help="Maximum characters per draft chunk.",
    )

    parser.add_argument(
        "--out",
        type=str,
        default="data/runs/fact_check.jsonl",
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
            print(f"  Queries: {len(research.queries)}")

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
            print(f"  Citations used: {', '.join(writer_output.source_ids_used)}")

            print("\n[3/3] Running fact-checker...")

            report = run_fact_check(
                topic=writer_output.topic,
                platform=writer_output.platform,
                draft=writer_output.draft,
                sources=research.sources,
                provider=args.provider,
                max_claims=args.max_claims,
                chunk_chars=args.chunk_chars,
                max_claims_per_chunk=args.max_claims_per_chunk,
                batch_size=args.batch_size,
            )

            print_report(report)

            append_jsonl(args.out, report)

        except Exception as exc:
            print(f"\nFAILED: {topic}")
            print(exc)
            failures.append(topic)

    get_client().flush()

    if failures:
        print(f"\nFailed topics: {failures}")
        raise SystemExit(1)

    print("\nFact-check smoke complete.")
    print("Check Langfuse traces and data/runs/fact_check.jsonl.")


if __name__ == "__main__":
    main()