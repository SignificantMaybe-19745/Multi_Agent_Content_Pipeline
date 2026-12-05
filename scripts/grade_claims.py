"""Hand-grade fact-checker verdicts to validate the unsupported-claim metric.

Blind protocol: you label each claim BEFORE the verifier's verdict is revealed,
so your judgement is not anchored by it.

Evidence shown is reconstructed to match what the verifier actually saw: ranked
passages from full_text in "passages" mode, or the legacy excerpt slice in
"excerpt" mode. full_text is excluded from run JSONL, so it is loaded from the
run's fixture or the search cache.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.evidence import select_source_evidence
from graph.config import (
    DEFAULT_FIXTURE_DIR,
    PASSAGE_CHARS,
    VERIFIER_EVIDENCE_CHARS_PER_CLAIM,
)
from graph.fixtures import fixture_path_for, load_fixture
RUBRIC = """
RUBRIC (apply identically to every claim):
  SUPPORTED   - every specific detail (numbers, named methods, mechanisms,
                causal links) is stated in the evidence. Paraphrase is fine.
                Synonyms are fine. Do NOT require exact keywords.
  UNSUPPORTED - a specific detail is absent, OR the claim adds a causal /
                comparative / scope claim ("because", "best in industry",
                "prohibitive") the evidence does not state.
  CONTRADICTED- evidence states the opposite.
  TRUNCATED   - evidence is clipped and you cannot decide.
"""

VERDICT_KEYS: dict[str, str] = {
    "s": "SUPPORTED",
    "u": "UNSUPPORTED",
    "c": "CONTRADICTED",
    "t": "TRUNCATED",
}
QUOTE_NOT_FOUND_REASON = "Quote not found in cited sources"
SEPARATOR = "-" * 78
DEFAULT_SAMPLE = 20
DEFAULT_SEED = 42
DEFAULT_OUT = "data/eval/claim_grading.jsonl"
DEFAULT_CACHE = "data/cache/search.sqlite3"
FULL_TEXT_PREVIEW_CHARS = 4000


def load_run(
    path: str,
    topic: str | None,
    platform: str | None,
    config: str | None,
    evidence_mode: str | None,
) -> dict[str, Any]:
    """Load the most recent matching run from a pipeline JSONL file."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    def matches(row: dict[str, Any]) -> bool:
        cfg = row.get("config", {})
        if topic and row.get("topic") != topic:
            return False
        if platform and row.get("platform") != platform:
            return False
        if config and not cfg.get("config_name", "").startswith(config):
            return False
        if evidence_mode and cfg.get("evidence_mode") != evidence_mode:
            return False
        return True

    matching = [row for row in rows if matches(row)]
    if not matching:
        raise SystemExit("No matching run found. Check your filters.")
    return matching[-1]


def load_full_texts(run: dict[str, Any], fixture_dir: str, cache_path: str) -> dict[str, str]:
    """Recover full_text by URL from the run's fixture, then the search cache.

    full_text is deliberately absent from run JSONL, so grading must rejoin it
    from a source of truth rather than silently falling back to the excerpt.
    """
    texts: dict[str, str] = {}

    fixture_path = run.get("config", {}).get("fixture_path")
    candidates: list[Path] = []
    if fixture_path:
        candidates.append(Path(fixture_path))
    candidates.append(fixture_path_for(fixture_dir, run.get("topic", "")))

    for path in candidates:
        if not path.exists():
            continue
        try:
            fixture = load_fixture(path)
        except Exception as exc:
            print(f"  warning: could not read fixture {path}: {exc}")
            continue
        for source in fixture.sources:
            if source.full_text:
                texts[source.url] = source.full_text
        if texts:
            print(f"  full_text from fixture: {path}")
            break

    cache = Path(cache_path)
    if cache.exists():
        try:
            with sqlite3.connect(cache) as conn:
                for (payload,) in conn.execute("SELECT response_json FROM search_cache"):
                    for item in json.loads(payload).get("results", []):
                        url = item.get("url")
                        raw = item.get("raw_content") or ""
                        if url and raw and url not in texts:
                            texts[url] = raw
        except Exception as exc:
            print(f"  warning: could not read search cache: {exc}")

    return texts


def gradable_claims(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Claims that went through LLM verification (have cited sources)."""
    return [c for c in run.get("claims", []) if c.get("source_ids")]


def build_evidence_view(
    claim: dict[str, Any],
    sources: dict[str, Any],
    full_texts: dict[str, str],
    config: dict[str, Any],
) -> tuple[str, bool]:
    """Reproduce the evidence block the verifier saw for this claim.

    Returns:
        (rendered evidence, whether any cited source lacked full_text)
    """
    mode = config.get("evidence_mode", "passages")
    passage_chars = config.get("passage_chars", PASSAGE_CHARS)
    budget = config.get("verifier_evidence_chars_per_claim", VERIFIER_EVIDENCE_CHARS_PER_CLAIM)

    cited = [sources[sid] for sid in claim["source_ids"] if sid in sources]
    if not cited:
        return "(no cited sources present in run)", True

    per_source = max(80, budget // len(cited))
    blocks: list[str] = []
    missing = False

    for source in cited:
        full_text = full_texts.get(source.get("url", ""), "")
        if not full_text:
            missing = True

        view = type(
            "SourceView",
            (),
            {
                "id": source.get("id", "?"),
                "url": source.get("url", ""),
                "title": source.get("title", ""),
                "excerpt": source.get("excerpt", ""),
                "full_text": full_text,
            },
        )()

        body = select_source_evidence(
            source=view,
            query=claim["text"],
            budget_chars=per_source,
            mode=mode,
            target_chars=passage_chars,
        )
        marker = "" if full_text else "  [NO FULL TEXT — excerpt fallback]"
        blocks.append(f"[{view.id}] {view.title}{marker}\n{body or '(empty)'}")

    return "\n\n".join(blocks), missing


def show_claim(
    index: int,
    total: int,
    claim: dict[str, Any],
    evidence: str,
    missing_full_text: bool,
) -> None:
    """Print the claim and its reconstructed evidence, without the verdict."""
    print("\n" + SEPARATOR)
    print(f"[{index}/{total}] {claim['id']}   cited: {', '.join(claim['source_ids'])}")
    if claim.get("reason") == QUOTE_NOT_FOUND_REASON:
        print("NOTE: this verdict was set by the code quote-guardrail, not the LLM.")
    if missing_full_text:
        print("WARNING: some cited sources had no full_text; evidence may be incomplete.")
    print(SEPARATOR)
    print(f"CLAIM: {claim['text']}\n")
    print(RUBRIC)
    print(evidence)


def ask_verdict() -> str | None:
    """Return your label, None to skip. Raises KeyboardInterrupt on quit."""
    while True:
        raw = input(
            "\nYour verdict [s]upported/[u]nsupported/[c]ontradicted/"
            "[t]runcated-evidence/[k]skip/[q]uit: "
        ).strip().lower()
        if raw in VERDICT_KEYS:
            return VERDICT_KEYS[raw]
        if raw == "k":
            return None
        if raw == "q":
            raise KeyboardInterrupt
        print("Enter s, u, c, t, k or q.")


def cohen_kappa(records: list[dict[str, Any]]) -> float | None:
    """Cohen's kappa between human and verifier labels, or None if undefined."""
    if not records:
        return None

    labels = sorted({r["human"] for r in records} | {r["verifier"] for r in records})
    total = len(records)
    observed = sum(1 for r in records if r["human"] == r["verifier"]) / total

    expected = 0.0
    for label in labels:
        p_human = sum(1 for r in records if r["human"] == label) / total
        p_verifier = sum(1 for r in records if r["verifier"] == label) / total
        expected += p_human * p_verifier

    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def report_block(title: str, records: list[dict[str, Any]]) -> None:
    """Print agreement statistics for one stratum."""
    if not records:
        return

    agree = sum(1 for r in records if r["human"] == r["verifier"])
    kappa = cohen_kappa(records)
    kappa_text = f"{kappa:.3f}" if kappa is not None else "undefined"

    print(f"\n{title}: {agree}/{len(records)} = {agree / len(records):.1%}  kappa={kappa_text}")

    for verdict in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED"):
        subset = [r for r in records if r["verifier"] == verdict]
        if subset:
            hit = sum(1 for r in subset if r["human"] == verdict)
            print(f"    verifier={verdict:<13} {hit}/{len(subset)} agreed")


def summarize(records: list[dict[str, Any]]) -> None:
    """Report agreement overall and split by how the verdict was produced."""
    truncated = [r for r in records if r["human"] == "TRUNCATED"]
    graded = [r for r in records if r["human"] not in (None, "TRUNCATED")]

    print("\n" + SEPARATOR)
    print("GRADING SUMMARY")
    print(SEPARATOR)

    if truncated:
        print(f"\nEXCLUDED — evidence truncated/unusable: {len(truncated)}/{len(records)}")
        for r in truncated:
            print(f"  {r['claim_id']}: {r['text'][:80]}")

    if not graded:
        print("\nNothing judgeable.")
        return

    report_block("ALL JUDGEABLE", graded)
    report_block(
        "LLM VERDICTS",
        [r for r in graded if r["verifier_reason"] != QUOTE_NOT_FOUND_REASON],
    )
    report_block(
        "QUOTE-GUARDRAIL OVERRIDES",
        [r for r in graded if r["verifier_reason"] == QUOTE_NOT_FOUND_REASON],
    )

    stricter = sum(
        1 for r in graded if r["human"] == "SUPPORTED" and r["verifier"] == "UNSUPPORTED"
    )
    looser = sum(
        1 for r in graded if r["human"] == "UNSUPPORTED" and r["verifier"] == "SUPPORTED"
    )
    print(f"\n  verifier STRICTER than you (you=S, it=U): {stricter}")
    print(f"  verifier LOOSER  than you (you=U, it=S): {looser}")

    disagreements = [r for r in graded if r["human"] != r["verifier"]]
    if disagreements:
        print("\nDISAGREEMENTS")
        for r in disagreements:
            print(f"  {r['claim_id']}: you={r['human']} verifier={r['verifier']}")
            print(f"    {r['text'][:90]}")
            print(f"    verifier reason: {r['verifier_reason'][:90]}")


def main() -> None:
    """Run the blind grading session and append results to JSONL."""
    parser = argparse.ArgumentParser(description="Blind hand-grading of fact-checker verdicts")
    parser.add_argument("--run", default="data/runs/pipeline.jsonl")
    parser.add_argument("--topic", default=None)
    parser.add_argument("--platform", default=None)
    parser.add_argument("--config", default=None, help="Prefix match, e.g. D")
    parser.add_argument("--evidence-mode", choices=["passages", "excerpt"], default=None)
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--fixture-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument(
        "--show-full-text",
        action="store_true",
        help="Also print the first chars of each cited source's full page text",
    )
    args = parser.parse_args()

    run = load_run(args.run, args.topic, args.platform, args.config, args.evidence_mode)
    config = run.get("config", {})
    sources = {s["id"]: s for s in run.get("sources", [])}

    print(f"Run: {run['topic']} | {run['platform']} | {config.get('config_name')}")
    print(f"Evidence mode: {config.get('evidence_mode', 'passages')}")
    full_texts = load_full_texts(run, args.fixture_dir, args.cache)
    print(f"Recovered full_text for {len(full_texts)} URLs")

    pool = gradable_claims(run)
    if not pool:
        raise SystemExit("No verified claims in this run.")

    random.Random(args.seed).shuffle(pool)
    sample = pool[: args.sample]

    print(f"Verified claims: {len(pool)} | grading {len(sample)} | seed {args.seed}")
    print("\nJudge ONLY from the evidence shown. Partial support = UNSUPPORTED.")
    print("Use 't' when the evidence is clipped or unusable and you cannot decide.")

    records: list[dict[str, Any]] = []
    try:
        for index, claim in enumerate(sample, start=1):
            evidence, missing = build_evidence_view(claim, sources, full_texts, config)
            show_claim(index, len(sample), claim, evidence, missing)

            if args.show_full_text:
                for sid in claim["source_ids"]:
                    source = sources.get(sid, {})
                    text = full_texts.get(source.get("url", ""), "")
                    print(f"\n--- full_text[{sid}] ({len(text)} chars) ---")
                    print(text[:FULL_TEXT_PREVIEW_CHARS] or "(unavailable)")

            human = ask_verdict()
            print(f"\n  VERIFIER: {claim['verdict']}")
            print(f"  reason: {claim.get('reason', '')}")
            if claim.get("quote"):
                print(f"  quote: {claim['quote']}")

            records.append(
                {
                    "claim_id": claim["id"],
                    "text": claim["text"],
                    "source_ids": claim["source_ids"],
                    "human": human,
                    "verifier": claim["verdict"],
                    "verifier_reason": claim.get("reason", ""),
                    "had_full_text": not missing,
                }
            )
    except KeyboardInterrupt:
        print("\nStopped early; saving what you graded.")

    summarize(records)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "topic": run["topic"],
                    "platform": run["platform"],
                    "config": config.get("config_name"),
                    "evidence_mode": config.get("evidence_mode", "passages"),
                    "seed": args.seed,
                    "records": records,
                }
            )
            + "\n"
        )
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()