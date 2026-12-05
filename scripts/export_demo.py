"""Export compact, self-contained demo payloads from saved runs.

Produces one JSON per topic under data/demo/. The Streamlit app reads only these
files: no API keys, no LLM calls, no fixture reads at render time.

Copyright note: full scraped page text is NEVER exported. Only the evidence
passages the verifier actually saw (reconstructed deterministically) plus source
titles and URLs.

Usage:
    python -m scripts.export_demo --topics-file data/topics_grid.txt --limit 3
    python -m scripts.export_demo --topic "Why cache invalidation strategies fail at scale"
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.citations import split_sentences, strip_citations
from agents.evidence import build_evidence_block
from graph.config import (
    DEFAULT_FIXTURE_DIR,
    MIN_EVIDENCE_CHARS,
    PASSAGE_CHARS,
    VERIFIER_EVIDENCE_CHARS_PER_CLAIM,
)
from graph.fixtures import load_fixture, slugify

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = "data/demo"
GROUNDED_CONFIGS = ("C", "D", "E", "F")


@dataclass
class EvidenceSrc:
    """Minimal source view for evidence reconstruction."""

    id: str
    url: str
    title: str
    excerpt: str
    full_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export demo payloads")
    parser.add_argument("--topics-file", default=None)
    parser.add_argument("--topic", action="append", default=None)
    parser.add_argument("--platform", default="medium")
    parser.add_argument("--grid", default="data/runs/grid.jsonl")
    parser.add_argument("--baseline", default="data/runs/baseline_grid.jsonl")
    parser.add_argument("--scored", default="data/eval/scored_runs.jsonl")
    parser.add_argument("--judges", nargs="*", default=None)
    parser.add_argument("--fixtures-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-evidence-chars", type=int, default=1600)
    return parser.parse_args()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.exists():
        return []
    return [json.loads(l) for l in file.read_text(encoding="utf-8").splitlines() if l.strip()]


def label(row: dict[str, Any]) -> str:
    name = (row.get("config") or {}).get("config_name") or row.get("config_name") or "A_baseline"
    return name[:1].upper()


def dedupe_scored(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Last scored row per (config, topic) wins."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        out[(label(row), row.get("topic", ""))] = row
    return out


def read_topics(args: argparse.Namespace) -> list[str]:
    topics = list(args.topic or [])
    if args.topics_file:
        for line in Path(args.topics_file).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                topics.append(stripped)
    seen: set[str] = set()
    return [t for t in topics if not (t in seen or seen.add(t))]


def load_fixture_sources(topic: str, fixtures_dir: str) -> dict[str, EvidenceSrc]:
    path = Path(fixtures_dir) / f"{slugify(topic)}.json"
    if not path.exists():
        logger.warning("no fixture for %s at %s", topic, path)
        return {}
    fixture = load_fixture(path)
    return {
        s.id: EvidenceSrc(s.id, s.url, s.title, s.excerpt, s.full_text)
        for s in fixture.sources
    }


def reconstruct_evidence(
    claim: dict[str, Any],
    sources: dict[str, EvidenceSrc],
    budget: int,
    max_chars: int,
) -> str:
    """Rebuild the evidence block the verifier saw for this claim."""
    cited = [sources[sid] for sid in claim.get("source_ids", []) if sid in sources]
    if not cited:
        return ""
    per_source = max(MIN_EVIDENCE_CHARS, budget // len(cited))
    block = build_evidence_block(
        sources=cited,
        query=claim.get("text", ""),
        per_source_chars=per_source,
        total_chars=budget,
        mode="passages",
        target_chars=PASSAGE_CHARS,
    )
    return block[:max_chars]


def build_sentences(
    draft: str,
    claims: list[dict[str, Any]],
    sources: dict[str, EvidenceSrc],
    include_evidence: bool,
    max_evidence_chars: int,
) -> list[dict[str, Any]]:
    """Map each draft sentence to its claim verdict, or mark it unchecked."""
    by_key = {strip_citations(c["text"]): c for c in claims}
    sentences: list[dict[str, Any]] = []

    for sentence in split_sentences(draft):
        key = strip_citations(sentence)
        claim = by_key.get(key)

        if claim is None:
            sentences.append(
                {
                    "text": sentence,
                    "checked": False,
                    "verdict": None,
                    "reason": None,
                    "quote": None,
                    "source_ids": [],
                    "evidence": "",
                }
            )
            continue

        evidence = (
            reconstruct_evidence(claim, sources, VERIFIER_EVIDENCE_CHARS_PER_CLAIM, max_evidence_chars)
            if include_evidence
            else ""
        )
        sentences.append(
            {
                "text": sentence,
                "checked": True,
                "verdict": claim.get("verdict"),
                "reason": claim.get("reason"),
                "quote": claim.get("quote"),
                "source_ids": claim.get("source_ids", []),
                "evidence": evidence,
            }
        )

    return sentences


def rounds_of(row: dict[str, Any]) -> list[dict[str, Any]]:
    selected = row.get("selected_round")
    out = []
    for snap in sorted(row.get("round_snapshots", []), key=lambda s: s["round"]):
        out.append(
            {
                "round": snap["round"],
                "draft": snap.get("draft", ""),
                "unsupported": snap.get("unsupported_count"),
                "uncited": snap.get("uncited_count"),
                "editor_score": snap.get("editor_score"),
                "selected": snap["round"] == selected,
            }
        )
    return out


def router_history_of(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "round": e.get("round"),
            "decision": e.get("decision"),
            "reason": e.get("reason"),
        }
        for e in row.get("history", [])
        if e.get("node") == "router"
    ]


def metrics_of(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("metrics") or {}
    return {
        "total_tokens": m.get("total_tokens"),
        "wall_clock_seconds": m.get("wall_clock_seconds"),
        "per_agent": m.get("per_agent", {}),
    }


def judge_of(topic: str, judge_files: list[str]) -> list[dict[str, Any]]:
    out = []
    for path in judge_files:
        for row in load_jsonl(path):
            if row.get("topic") == topic:
                out.append(
                    {
                        "judge": Path(path).stem.replace("judged_", ""),
                        "left": row.get("left"),
                        "right": row.get("right"),
                        "winner": row.get("winner_config"),
                        "reason": row.get("reason"),
                    }
                )
    return out


def build_topic_payload(
    topic: str,
    platform: str,
    grid_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    scored: dict[tuple[str, str], dict[str, Any]],
    judge_files: list[str],
    fixtures_dir: str,
    include_evidence: bool,
    max_evidence_chars: int,
) -> dict[str, Any] | None:
    sources = load_fixture_sources(topic, fixtures_dir)
    if not sources:
        return None

    configs: dict[str, Any] = {}

    # Grounded configs from the grid
    for row in grid_rows:
        if row.get("topic") != topic or row.get("platform") != platform:
            continue
        cfg = label(row)
        score = scored.get((cfg, topic), {})
        configs[cfg] = {
            "config_name": (row.get("config") or {}).get("config_name", cfg),
            "draft": row.get("final_draft", ""),
            "corpus_unsupported_rate": score.get("corpus_unsupported_rate"),
            "internal_unsupported_rate": row.get("unsupported_rate"),
            "quote_failures": row.get("quote_failures"),
            "rounds": rounds_of(row),
            "router_history": router_history_of(row),
            "selected_round": row.get("selected_round"),
            "metrics": metrics_of(row),
            "sentences": build_sentences(
                row.get("final_draft", ""),
                row.get("claims", []),
                sources,
                include_evidence,
                max_evidence_chars,
            ),
        }

    # Baseline (config A) from baseline + scored claims
    base = next((r for r in baseline_rows if r.get("topic") == topic), None)
    score_a = scored.get(("A", topic), {})
    if base is not None:
        configs["A"] = {
            "config_name": "A_baseline",
            "draft": base.get("post", ""),
            "corpus_unsupported_rate": score_a.get("corpus_unsupported_rate"),
            "internal_unsupported_rate": None,
            "quote_failures": score_a.get("quote_failures"),
            "rounds": [],
            "router_history": [],
            "selected_round": 1,
            "metrics": {
                "total_tokens": base.get("total_tokens"),
                "wall_clock_seconds": base.get("latency_seconds"),
                "per_agent": {},
            },
            "sentences": build_sentences(
                base.get("post", ""),
                score_a.get("claims", []),
                sources,
                include_evidence,
                max_evidence_chars,
            ),
        }

    if not configs:
        return None

    return {
        "topic": topic,
        "platform": platform,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_titles": {sid: s.title for sid, s in sources.items()},
        "source_urls": {sid: s.url for sid, s in sources.items()},
        "configs": configs,
        "judge": judge_of(topic, judge_files),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    grid_rows = load_jsonl(args.grid)
    baseline_rows = load_jsonl(args.baseline)
    scored = dedupe_scored(load_jsonl(args.scored))
    judge_files = args.judges or sorted(str(p) for p in Path("data/eval").glob("judged_*.jsonl"))

    topics = read_topics(args)[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for topic in topics:
        payload = build_topic_payload(
            topic=topic,
            platform=args.platform,
            grid_rows=grid_rows,
            baseline_rows=baseline_rows,
            scored=scored,
            judge_files=judge_files,
            fixtures_dir=args.fixtures_dir,
            include_evidence=True,
            max_evidence_chars=args.max_evidence_chars,
        )
        if payload is None:
            print(f"SKIP (no fixture or runs): {topic}")
            continue

        path = out_dir / f"{slugify(topic)}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        size_kb = path.stat().st_size / 1024
        n_cfg = len(payload["configs"])
        print(f"wrote {path} ({size_kb:.0f} KB, {n_cfg} configs)")
        written += 1

    print(f"\nExported {written} topic payload(s) to {out_dir}")


if __name__ == "__main__":
    main()