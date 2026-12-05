"""Aggregate grid + corpus-scored results into the tables the write-up needs.

Joins generation records (grid.jsonl) with external corpus scoring
(scored_runs.jsonl) and reports, per config: grounding, the uncited-vs-cited
decomposition, cost, and revision effect.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze ablation results")
    parser.add_argument("--grid", nargs="+", default=["data/runs/grid.jsonl"])
    parser.add_argument("--scored", default="data/eval/scored_runs.jsonl")
    parser.add_argument("--out", default="data/eval/summary.json")
    return parser.parse_args()


def label(name: str) -> str:
    """Config letter from a config_name like 'D_full_1round' or 'A_baseline'."""
    return (name or "?")[:1].upper()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.exists():
        return []
    return [json.loads(l) for l in file.read_text(encoding="utf-8").splitlines() if l.strip()]


def cell_key(row: dict[str, Any]) -> tuple[str, str, str]:
    name = (row.get("config") or {}).get("config_name") or row.get("config_name") or "A_baseline"
    return (label(name), row.get("topic", ""), row.get("platform", ""))


def decomposition(claims: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Return (uncited, cited_but_failed, total)."""
    uncited = sum(1 for c in claims if not c.get("source_ids"))
    cited_fail = sum(
        1 for c in claims if c.get("source_ids") and c.get("verdict") != "SUPPORTED"
    )
    return uncited, cited_fail, len(claims)


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def main() -> None:
    args = parse_args()

    grid: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in args.grid:
        for row in load_jsonl(path):
            grid[cell_key(row)] = row  # last write wins (retries)

    scored: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in load_jsonl(args.scored):
        scored[cell_key(row)] = row

    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, score in scored.items():
        by_config[key[0]].append({"key": key, "score": score, "gen": grid.get(key)})

    print("=" * 96)
    print("TABLE 1 — Grounding by config (corpus = supported by ANY fixture source)")
    print("=" * 96)
    print(f"{'CFG':<4} {'N':<4} {'corpus_mean':<12} {'corpus_med':<11} {'internal_mean':<14} {'uncited':<9} {'cited_fail':<10}")
    summary: dict[str, Any] = {}

    for cfg in sorted(by_config):
        rows = by_config[cfg]
        corpus = [r["score"]["corpus_unsupported_rate"] for r in rows]
        internal = [
            r["gen"]["unsupported_rate"]
            for r in rows
            if r["gen"] and r["gen"].get("unsupported_rate") is not None
        ]
        uncited, cited_fail = [], []
        for r in rows:
            if r["gen"]:
                u, c, _ = decomposition(r["gen"].get("claims", []))
                uncited.append(u)
                cited_fail.append(c)

        print(
            f"{cfg:<4} {len(rows):<4} {str(mean(corpus)):<12} {str(median(corpus)):<11} "
            f"{str(mean(internal)):<14} {str(mean(uncited)):<9} {str(mean(cited_fail)):<10}"
        )
        summary[cfg] = {
            "n": len(rows),
            "corpus_mean": mean(corpus),
            "corpus_median": median(corpus),
            "internal_mean": mean(internal),
            "uncited_mean": mean(uncited),
            "cited_fail_mean": mean(cited_fail),
        }

    print("\n" + "=" * 96)
    print("TABLE 2 — Cost and revision effect")
    print("=" * 96)
    print(f"{'CFG':<4} {'tokens':<9} {'wall_s':<9} {'rounds':<8} {'selected':<9} {'regressed':<10} {'truncated':<10}")

    for cfg in sorted(by_config):
        rows = [r for r in by_config[cfg] if r["gen"]]
        timed = [r for r in rows if isinstance(r["gen"].get("metrics"), dict)]
        tokens = [r["gen"]["metrics"].get("total_tokens") for r in timed]
        tokens = [t for t in tokens if t is not None]
        wall = [
            r["gen"].get("wall_clock_seconds") or r["gen"].get("latency_seconds")
            for r in rows
        ]
        wall = [w for w in wall if w is not None]
        rounds = [r["gen"].get("rounds_used", 1) for r in rows]
        selected = [r["gen"].get("selected_round") or r["gen"].get("rounds_used") or 1 for r in rows]
        regressed = sum(
            1 for r in rows
            if (r["gen"].get("selected_round") or 0) < (r["gen"].get("rounds_used") or 0)
        )
        truncated = sum(1 for r in by_config[cfg] if r["score"].get("claims_truncated"))
        if not tokens:
            tokens = [
                r["gen"]["total_tokens"] for r in rows
                if r["gen"].get("total_tokens") is not None
            ]
        print(
            f"{cfg:<4} {str(mean(tokens)):<9} {str(mean(wall)):<9} {str(mean(rounds)):<8} "
            f"{str(mean(selected)):<9} {regressed:<10} {truncated:<10}"
        )
        summary[cfg].update(
            {
                "tokens_mean": mean(tokens),
                "wall_mean": mean(wall),
                "rounds_mean": mean(rounds),
                "regressed": regressed,
                "truncated": truncated,
                "selected_mean": mean(selected),
            }
        )

    print("\n" + "=" * 96)
    print("TABLE 3 — Revision effect: selected round (biased) vs last round (unbiased)")
    print("=" * 96)
    print(f"{'CFG':<4} {'n':<4} {'sel_delta':<11} {'last_delta':<12} {'sel_improved':<14} {'last_improved':<14}")
    for cfg in ("B", "C", "E", "F"):
        sel_deltas, last_deltas = [], []
        for r in by_config.get(cfg, []):
            gen = r["gen"]
            if not gen:
                continue
            snaps = sorted(gen.get("round_snapshots", []), key=lambda s: s["round"])
            if len(snaps) < 2:
                continue
            first, last = snaps[0], snaps[-1]
            best = next((s for s in snaps if s["round"] == gen.get("selected_round")), last)
            sel_deltas.append(best["unsupported_count"] - first["unsupported_count"])
            last_deltas.append(last["unsupported_count"] - first["unsupported_count"])
        if sel_deltas:
            print(
                f"{cfg:<4} {len(sel_deltas):<4} {str(mean(sel_deltas)):<11} {str(mean(last_deltas)):<12} "
                f"{sum(1 for d in sel_deltas if d < 0)}/{len(sel_deltas):<12} "
                f"{sum(1 for d in last_deltas if d < 0)}/{len(last_deltas):<12}"
            )
            summary[cfg]["revision_selected_delta"] = mean(sel_deltas)
            summary[cfg]["revision_last_delta"] = mean(last_deltas)
            summary[cfg]["revision_last_improved"] = sum(1 for d in last_deltas if d < 0)
            summary[cfg]["revision_n"] = len(last_deltas)

    print("\n" + "=" * 96)
    print("TABLE 4 — Worst 8 cells by corpus rate")
    print("=" * 96)
    flat = sorted(
        ((r["score"]["corpus_unsupported_rate"], k) for rows in by_config.values() for r in rows for k in [r["key"]]),
        reverse=True,
    )
    for rate, key in flat[:8]:
        print(f"{rate:.3f} | {key[0]} | {key[1][:60]}")

    missing = [k for k in grid if k not in scored]
    if missing:
        print(f"\nWARNING: {len(missing)} generated cells have no corpus score")
    if "A" not in by_config:
        print("\nWARNING: no config A rows scored — you still have no baseline comparison")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    md = ["# Results tables (generated — do not hand-edit)\n"]
    md.append("## Grounding by configuration\n")
    md.append("| Config | n | Corpus mean | Corpus median | Internal mean | Uncited | Cited fail |")
    md.append("|---|:-:|---|---|---|---|---|")
    for cfg in sorted(summary):
        s = summary[cfg]
        md.append(
            f"| {cfg} | {s['n']} | {s['corpus_mean']} | {s['corpus_median']} | "
            f"{s['internal_mean']} | {s['uncited_mean']} | {s['cited_fail_mean']} |"
        )
    md.append("\n## Cost and revision\n")
    md.append("| Config | Tokens | Wall (s) | Rounds | Selected | Earlier round won | Truncated |")
    md.append("|---|---|---|---|---|:-:|:-:|")
    for cfg in sorted(summary):
        s = summary[cfg]
        md.append(
            f"| {cfg} | {s.get('tokens_mean')} | {s.get('wall_mean')} | {s.get('rounds_mean')} | "
            f"{s.get('selected_mean', '')} | {s.get('regressed', 0)} | {s.get('truncated', 0)} |"
        )
    Path("data/eval/results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved data/eval/results_tables.md — paste these into the README verbatim")
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()