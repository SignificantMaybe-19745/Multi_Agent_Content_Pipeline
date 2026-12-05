"""Paired A/B of the revision operator on identical saved round-1 state.

Replays the same draft, flagged claims and editor notes through two arms:
  baseline     — expansion permitted (original behaviour)
  no_expansion — expansion-filtered notes + do-not-lengthen rule

Both arms use the same temperature, so the only variable is the revision prompt.
Optionally re-verifies each revised draft for a grounding comparison.

Usage:
    python -m scripts.revision_ab --config F --limit 5 --verify
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from langfuse import get_client

from agents.citations import find_uncited_sentences, split_sentences
from agents.fact_checker import run_fact_check
from agents.llm import invoke_llm_with_fallback
from agents.writer import build_revision_messages
from graph.fixtures import fixture_path_for, load_fixture
from graph.nodes import _EXPANSION_MARKERS
from graph.state import Claim, EditorFeedback

logger = logging.getLogger(__name__)

DEFAULT_OUT = "data/eval/revision_ab.jsonl"
ARMS = ("baseline", "no_expansion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired revision-operator A/B")
    parser.add_argument("--grid", default="data/runs/grid.jsonl")
    parser.add_argument("--config", default="F", help="Config letter to replay")
    parser.add_argument("--fixture-dir", default="data/fixtures")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--verify", action="store_true", help="Re-check revised drafts")
    parser.add_argument("--sleep", type=float, default=1.0)
    return parser.parse_args()


def editor_notes(feedback: EditorFeedback | None, arm: str) -> list[str]:
    if feedback is None:
        return []
    notes = list(feedback.must_fix) + list(feedback.suggestions)
    if arm == "no_expansion":
        notes = [n for n in notes if not any(m in n.lower() for m in _EXPANSION_MARKERS)]
    return notes


def flagged_from(draft: str, claims: list[Claim]) -> list[Any]:
    """Rebuild the revision work list exactly as writer_node does."""
    from agents.writer import FlaggedClaim
    from graph.state import Verdict

    flagged = [
        FlaggedClaim(
            claim_id=c.id, text=c.text, verdict=c.verdict.value,
            reason=c.reason or "", source_ids=list(c.source_ids),
        )
        for c in claims
        if c.verdict in (Verdict.CONTRADICTED, Verdict.UNSUPPORTED)
    ]
    for index, sentence in enumerate(find_uncited_sentences(draft), start=1):
        flagged.append(
            FlaggedClaim(
                claim_id=f"U{index}", text=sentence, verdict="UNCITED",
                reason="Sentence has no [S#] citation.", source_ids=[],
            )
        )
    return flagged


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    rows = [json.loads(l) for l in Path(args.grid).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["config"]["config_name"].startswith(args.config)]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out_path.open("a", encoding="utf-8") as handle:
        for row in rows[: args.limit]:
            topic = row["topic"]
            snaps = sorted(row.get("round_snapshots", []), key=lambda s: s["round"])
            if not snaps:
                continue

            first = snaps[0]
            draft = first["draft"]
            claims = [Claim.model_validate(c) for c in first.get("claims", [])]
            feedback = (
                EditorFeedback.model_validate(first["editor_feedback"])
                if first.get("editor_feedback") else None
            )

            fixture_path = fixture_path_for(args.fixture_dir, topic)
            if not fixture_path.exists():
                logger.warning("no fixture for %s; skipping", topic)
                continue
            sources = load_fixture(fixture_path).sources

            flagged = flagged_from(draft, claims)
            base_words = len(draft.split())
            base_uncited = len(find_uncited_sentences(draft))
            base_sentences = set(split_sentences(draft))

            print(f"\n{topic[:60]} | {len(flagged)} flagged | {base_words} words")

            for arm in ARMS:
                messages = build_revision_messages(
                    topic=topic,
                    platform=row["platform"],
                    current_draft=draft,
                    sources=sources,
                    flagged_claims=flagged,
                    editor_notes=editor_notes(feedback, arm),
                    forbid_expansion=(arm == "no_expansion"),
                )

                start = time.perf_counter()
                try:
                    response, model = invoke_llm_with_fallback(
                        messages=messages, provider=args.provider,
                        temperature=args.temperature, run_name=f"revision_ab.{arm}",
                    )
                except Exception:
                    logger.exception("revision failed for %s (%s)", topic, arm)
                    continue
                latency = time.perf_counter() - start

                text = response.content if isinstance(response.content, str) else str(response.content)
                revised = text.strip()
                if not revised:
                    logger.warning("empty revision for %s (%s)", topic, arm)
                    continue

                new_sentences = set(split_sentences(revised))
                uncited = len(find_uncited_sentences(revised))
                words = len(revised.split())

                record: dict[str, Any] = {
                    "topic": topic,
                    "arm": arm,
                    "model": model,
                    "temperature": args.temperature,
                    "flagged_count": len(flagged),
                    "base_words": base_words,
                    "revised_words": words,
                    "word_growth": words - base_words,
                    "base_uncited": base_uncited,
                    "revised_uncited": uncited,
                    "uncited_delta": uncited - base_uncited,
                    "sentences_added": len(new_sentences - base_sentences),
                    "sentences_removed": len(base_sentences - new_sentences),
                    "guard_would_reject": uncited > base_uncited,
                    "latency_seconds": round(latency, 3),
                }

                if args.verify:
                    report = run_fact_check(
                        topic=topic, platform=row["platform"], draft=revised,
                        sources=sources, provider=args.provider,
                        evidence_mode="passages", prior_claims=claims,
                    )
                    record["unsupported_rate"] = report.unsupported_rate
                    record["total_claims"] = report.total_claims

                handle.write(json.dumps(record) + "\n")
                handle.flush()
                written += 1
                print(
                    f"  {arm:<13} words {words - base_words:+5d} | uncited {base_uncited}->{uncited} "
                    f"| +{record['sentences_added']}/-{record['sentences_removed']}"
                    + (f" | unsupported {record.get('unsupported_rate')}" if args.verify else "")
                )

                if args.sleep > 0:
                    time.sleep(args.sleep)

    get_client().flush()
    print(f"\nWrote {written} records to {out_path}")


if __name__ == "__main__":
    main()