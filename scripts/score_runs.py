"""Score any saved draft against a topic's frozen research corpus.

Produces corpus_unsupported_rate: the fraction of claims not supported by ANY
fixture source. Applied identically to grounded and ungrounded configs, so
A/B/C/D/E/F become comparable.

Usage:
    python -m scripts.score_runs --runs data/runs/baseline.jsonl --provider nvidia
    python -m scripts.score_runs --runs data/runs/ab_passages.jsonl --fixture-dir data/fixtures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from langfuse import get_client

from agents.fact_checker import run_fact_check
from graph.config import (
    DEFAULT_FIXTURE_DIR,
    SCORING_CANDIDATE_SOURCES,
    SCORING_EVIDENCE_CHARS_PER_CLAIM,
    SCORING_MAX_CLAIMS,
)
from graph.fixtures import fixture_path_for, load_fixture

logger = logging.getLogger(__name__)

DEFAULT_OUT = "data/eval/scored_runs.jsonl"
DRAFT_FIELDS = ("final_draft", "draft", "post", "output", "text")
DRAFT_KEY_HINTS = ("draft", "post", "content", "text", "output", "response", "article", "body")
MIN_DRAFT_CHARS = 200

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Score drafts against the research corpus")
    parser.add_argument("--runs", nargs="+", required=True, help="Run JSONL files to score")
    parser.add_argument("--fixture-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--config", default=None, help="Only score this config prefix")
    parser.add_argument("--topic", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-claims", type=int, default=SCORING_MAX_CLAIMS)
    parser.add_argument("--candidate-sources", type=int, default=SCORING_CANDIDATE_SOURCES)
    parser.add_argument(
        "--evidence-chars-per-claim", type=int, default=SCORING_EVIDENCE_CHARS_PER_CLAIM
    )
    parser.add_argument("--force", action="store_true", help="Re-score even if already present")
    return parser.parse_args()


def _longest_text(value: Any, best: list[str]) -> None:
    """Collect the longest plausible draft string from a nested record."""
    if isinstance(value, str):
        if len(value) > MIN_DRAFT_CHARS and len(value) > (len(best[0]) if best else 0):
            best[:] = [value]
    elif isinstance(value, dict):
        for key, item in value.items():
            if any(hint in key.lower() for hint in DRAFT_KEY_HINTS):
                _longest_text(item, best)
    elif isinstance(value, list):
        for item in value:
            _longest_text(item, best)


def extract_draft(row: dict[str, Any]) -> str:
    """Find the draft text in a run record, tolerating different schemas.

    Tries explicit fields first, then searches any draft-like key recursively and
    returns the longest string found. Records without a plausible draft are skipped.
    """
    for field in DRAFT_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value

    best: list[str] = []
    _longest_text(row, best)
    return best[0] if best else ""


def config_label(row: dict[str, Any]) -> str:
    """Best-effort config name across pipeline and baseline record shapes."""
    config = row.get("config")
    if isinstance(config, dict) and config.get("config_name"):
        return str(config["config_name"])
    return str(row.get("config_name") or row.get("label") or "A_baseline")


def record_key(row: dict[str, Any], draft: str) -> str:
    """Stable identity for resume: config + topic + platform + draft hash."""
    digest = hashlib.sha256(draft.encode("utf-8")).hexdigest()[:16]
    return f"{config_label(row)}|{row.get('topic')}|{row.get('platform')}|{digest}"


def load_done(path: Path) -> set[str]:
    """Keys already scored, for resumable runs."""
    if not path.exists():
        return set()
    keys: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            keys.add(json.loads(line).get("key", ""))
    return keys


def score_row(
    row: dict[str, Any],
    draft: str,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    """Verify one draft against its topic fixture. Returns None on failure."""
    topic = row.get("topic", "")
    path = fixture_path_for(args.fixture_dir, topic)
    if not path.exists():
        logger.warning("no fixture for %r at %s; skipping", topic, path)
        return None

    fixture = load_fixture(path)
    start = time.perf_counter()

    report = run_fact_check(
        topic=topic,
        platform=row.get("platform", "linkedin"),
        draft=draft,
        sources=fixture.sources,
        provider=args.provider,
        max_claims=args.max_claims,
        extraction_mode="sentence",
        prior_claims=None,
        evidence_mode="passages",
        source_scope="all",
        scoring_candidate_sources=args.candidate_sources,
        evidence_chars_per_claim=args.evidence_chars_per_claim,
    )

    internal = row.get("unsupported_rate")
    return {
        "key": record_key(row, draft),
        "config_name": config_label(row),
        "topic": topic,
        "platform": row.get("platform"),
        "evidence_mode": (row.get("config") or {}).get("evidence_mode", "n/a"),
        "fixture": str(path),
        "draft_chars": len(draft),
        "total_claims": report.total_claims,
        "supported": report.supported,
        "unsupported": report.unsupported,
        "contradicted": report.contradicted,
        "corpus_unsupported_rate": report.unsupported_rate,
        "internal_unsupported_rate": internal,
        "quote_failures": report.quote_failures,
        "claims_truncated": report.claims_truncated,
        "verification_failures": report.verification_failures,
                "claims": [
            {
                "id": c.id,
                "text": c.text,
                "source_ids": list(c.source_ids),
                "verdict": c.verdict.value,
                "reason": c.reason,
                "quote": c.quote,
            }
            for c in report.claims
        ],
        "scoring_latency_seconds": round(time.perf_counter() - start, 3),
        "candidate_sources": args.candidate_sources,
    }


def main() -> None:
    """Score every matching row, appending results and skipping done work."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.force else load_done(out_path)

    scored = 0
    skipped = 0
    failures = 0

    with out_path.open("a", encoding="utf-8") as handle:
        for runs_file in args.runs:
            for line in Path(runs_file).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)

                if args.config and not config_label(row).startswith(args.config):
                    continue
                if args.topic and row.get("topic") != args.topic:
                    continue

                draft = extract_draft(row)
                if not draft:
                    skipped += 1
                    continue

                key = record_key(row, draft)
                if key in done:
                    skipped += 1
                    continue

                if args.limit is not None and scored >= args.limit:
                    break

                print(f"\nSCORING {config_label(row)} | {row.get('topic')}")
                try:
                    result = score_row(row, draft, args)
                except Exception:
                    logger.exception("scoring failed")
                    failures += 1
                    continue

                if result is None:
                    failures += 1
                    continue

                handle.write(json.dumps(result) + "\n")
                handle.flush()
                done.add(key)
                scored += 1
                print(
                    f"  claims={result['total_claims']} "
                    f"corpus_unsupported={result['corpus_unsupported_rate']} "
                    f"internal={result['internal_unsupported_rate']} "
                    f"quote_unverified={result['quote_failures']}"
                )

    get_client().flush()
    print(f"\nScored {scored}, skipped {skipped}, failed {failures}. Saved to {out_path}")


if __name__ == "__main__":
    main()