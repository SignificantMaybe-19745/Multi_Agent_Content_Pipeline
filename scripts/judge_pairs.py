"""Blind pairwise prose-quality judgement, independent of the pipeline's editor.

Compares two configs' drafts on the same topic. Citation tags are stripped from
both so the judge scores prose, not citation density. Each pair is run in both
orders to detect position bias. The judge model should be a different family
from the writer's.

Usage:
    python -m scripts.judge_pairs --pairs C:F,A:F --judge-provider groq
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import get_client
from pydantic import BaseModel, Field

from agents.citations import strip_citations
from agents.llm import invoke_structured_with_fallback

logger = logging.getLogger(__name__)

DEFAULT_OUT = "data/eval/judged_pairs.jsonl"
MAX_DRAFT_CHARS = 7000
SEPARATOR = "-" * 70


class PairVerdict(BaseModel):
    """Judge output for one blind pair."""

    winner: Literal["X", "Y", "tie"]
    clarity: Literal["X", "Y", "tie"]
    density: Literal["X", "Y", "tie"]
    structure: Literal["X", "Y", "tie"]
    reason: str = Field(default="")


JUDGE_SYSTEM_PROMPT = """You are a senior editor judging prose quality only.

You are NOT judging factual accuracy, citations, or truthfulness. Ignore whether
claims are correct; assume both drafts are equally accurate.

Judge four axes:
- clarity: is the writing easy to follow, free of ambiguity and filler?
- density: does every sentence carry information, without padding?
- structure: is the piece organised so a reader can navigate it?
- overall: which draft would a demanding technical reader prefer?

Rules:
- Prefer concrete, specific writing over vague generalisation.
- Do not reward length. A shorter, tighter draft can win.
- Do not reward headings or tables unless they genuinely aid comprehension.
- "tie" is a valid answer when the drafts are genuinely comparable.
- Give a one-sentence reason naming the decisive difference.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blind pairwise prose judging")
    parser.add_argument("--grid", nargs="+", default=["data/runs/grid.jsonl", "data/runs/baseline_grid.jsonl"])
    parser.add_argument("--pairs", default="C:F,A:F", help="Comma-separated LEFT:RIGHT config letters")
    parser.add_argument("--judge-provider", default="groq")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--no-swap", action="store_true", help="Skip the reversed-order run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def label(row: dict[str, Any]) -> str:
    name = (row.get("config") or {}).get("config_name") or row.get("config_name") or "A_baseline"
    return name[:1].upper()


def draft_of(row: dict[str, Any]) -> str:
    for field in ("final_draft", "post", "draft"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def load_drafts(paths: list[str]) -> dict[tuple[str, str], str]:
    """Map (config letter, topic) -> citation-stripped draft."""
    drafts: dict[tuple[str, str], str] = {}
    for path in paths:
        file = Path(path)
        if not file.exists():
            continue
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = draft_of(row)
            if text:
                drafts[(label(row), row.get("topic", ""))] = strip_citations(text)[:MAX_DRAFT_CHARS]
    return drafts


def pair_key(topic: str, left: str, right: str, first: str) -> str:
    return f"{topic}|{left}|{right}|{first}"


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l).get("key", "") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def judge_once(
    topic: str, text_x: str, text_y: str, provider: str
) -> PairVerdict:
    """Ask the judge which draft is better prose. Raises on failure."""
    human = f"""Topic: {topic}

DRAFT X:
{text_x}

DRAFT Y:
{text_y}

Which draft is better prose? Return JSON with winner, clarity, density,
structure (each "X", "Y" or "tie") and a one-sentence reason."""

    verdict, _model = invoke_structured_with_fallback(
        schema=PairVerdict,
        messages=[SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=human)],
        provider=provider,
        temperature=0.0,
        run_name="judge.pair",
    )
    return verdict


def resolve(winner: str, first: str, second: str) -> str:
    """Map X/Y back to config letters."""
    if winner == "tie":
        return "tie"
    return first if winner == "X" else second


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    drafts = load_drafts(args.grid)
    topics = sorted({topic for _, topic in drafts})
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",") if ":" in p]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.force else load_done(out_path)
    rng = random.Random(args.seed)

    planned: list[tuple[str, str, str, str]] = []
    for topic in topics:
        for left, right in pairs:
            if (left, topic) not in drafts or (right, topic) not in drafts:
                continue
            orders = [(left, right)] if args.no_swap else [(left, right), (right, left)]
            for first, second in orders:
                if pair_key(topic, left, right, first) not in done:
                    planned.append((topic, left, right, first))

    print(f"Topics: {len(topics)} | pairs: {pairs} | planned judgements: {len(planned)}")
    rng.shuffle(planned)

    wins: dict[str, int] = {}
    with out_path.open("a", encoding="utf-8") as handle:
        for index, (topic, left, right, first) in enumerate(planned, start=1):
            second = right if first == left else left
            print(f"[{index}/{len(planned)}] {left} vs {right} | X={first} | {topic[:40]}")
            try:
                verdict = judge_once(topic, drafts[(first, topic)], drafts[(second, topic)], args.judge_provider)
            except Exception:
                logger.exception("judge failed")
                continue

            winner_config = resolve(verdict.winner, first, second)
            wins[winner_config] = wins.get(winner_config, 0) + 1
            handle.write(json.dumps({
                "key": pair_key(topic, left, right, first),
                "topic": topic,
                "left": left,
                "right": right,
                "shown_first": first,
                "winner_raw": verdict.winner,
                "winner_config": winner_config,
                "clarity": resolve(verdict.clarity, first, second),
                "density": resolve(verdict.density, first, second),
                "structure": resolve(verdict.structure, first, second),
                "reason": verdict.reason,
                "judge_provider": args.judge_provider,
            }) + "\n")
            handle.flush()

            if index < len(planned) and args.sleep > 0:
                time.sleep(args.sleep)

    get_client().flush()
    print(f"\nWins: {wins}\nSaved {out_path}")


if __name__ == "__main__":
    main()