"""Paired statistics for per-topic config comparisons. No scipy required.

Reports paired bootstrap CIs, exact sign tests, and exact Wilcoxon signed-rank
p-values. Small n makes exact tests preferable to normal approximations.

Usage:
    python -m scripts.paired_stats --pairs A:C,A:F,C:F,D:F,E:F
    python -m scripts.paired_stats --revision-ab
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
CI_LEVEL = 0.95
WILCOXON_EXACT_MAX_N = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired statistics on per-topic differences")
    parser.add_argument("--scored", default="data/eval/scored_runs.jsonl")
    parser.add_argument("--pairs", default="A:C,A:F,C:F,D:F,E:F")
    parser.add_argument("--revision-ab", default=None, help="Path to revision_ab.jsonl")
    parser.add_argument("--out", default="data/eval/paired_stats.md")
    return parser.parse_args()


def load(path: str) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.exists():
        return []
    return [json.loads(l) for l in file.read_text(encoding="utf-8").splitlines() if l.strip()]


def label(row: dict[str, Any]) -> str:
    return (row.get("config_name") or "?")[:1].upper()


def bootstrap_ci(diffs: Sequence[float], seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean paired difference."""
    if not diffs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    tail = (1 - CI_LEVEL) / 2
    lo = means[int(tail * BOOTSTRAP_RESAMPLES)]
    hi = means[min(int((1 - tail) * BOOTSTRAP_RESAMPLES), BOOTSTRAP_RESAMPLES - 1)]
    return (lo, hi)


def sign_test(wins: int, n: int) -> float:
    """One-sided exact sign-test p-value: P(X >= wins | p=0.5)."""
    if n == 0:
        return float("nan")
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks for tied absolute differences."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def wilcoxon_exact(diffs: Sequence[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value by enumeration.

    Zero differences are dropped. Falls back to a normal approximation with tie
    correction when n exceeds WILCOXON_EXACT_MAX_N.
    """
    nonzero = [d for d in diffs if d != 0]
    n = len(nonzero)
    if n == 0:
        return float("nan")

    magnitudes = [abs(d) for d in nonzero]
    ranks = _ranks(magnitudes)
    observed = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    total = sum(ranks)

    if n <= WILCOXON_EXACT_MAX_N:
        count = 0
        extreme = 0
        for mask in range(2 ** n):
            stat = sum(ranks[i] for i in range(n) if mask & (1 << i))
            count += 1
            if abs(stat - total / 2) >= abs(observed - total / 2) - 1e-9:
                extreme += 1
        return extreme / count

    mean = total / 2
    variance = sum(r * r for r in ranks) / 4
    if variance == 0:
        return float("nan")
    z = (observed - mean) / math.sqrt(variance)
    return math.erfc(abs(z) / math.sqrt(2))


def summarise(name: str, left: str, right: str, diffs: list[float]) -> dict[str, Any]:
    """Compute all paired statistics for one comparison."""
    n = len(diffs)
    wins = sum(1 for d in diffs if d < 0)  # right better (lower rate)
    losses = sum(1 for d in diffs if d > 0)
    lo, hi = bootstrap_ci(diffs)
    return {
        "comparison": name,
        "n": n,
        "mean_diff": round(statistics.mean(diffs), 4) if diffs else None,
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "right_better": wins,
        "left_better": losses,
        "ties": n - wins - losses,
        "sign_p_one_sided": round(sign_test(max(wins, losses), n), 4),
        "wilcoxon_p_two_sided": round(wilcoxon_exact(diffs), 4),
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Comparison | n | Mean Δ (right − left) | 95% CI | Right better | Left better | Ties | Sign p (1-sided) | Wilcoxon p (2-sided) |\n"
        "|---|:-:|---|---|:-:|:-:|:-:|---|---|\n"
    )
    lines = [
        f"| {r['comparison']} | {r['n']} | {r['mean_diff']} | [{r['ci_low']}, {r['ci_high']}] | "
        f"{r['right_better']} | {r['left_better']} | {r['ties']} | "
        f"{r['sign_p_one_sided']} | {r['wilcoxon_p_two_sided']} |"
        for r in rows
    ]
    return header + "\n".join(lines)


def main() -> None:
    args = parse_args()
    rows = load(args.scored)

    by_config: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_config[label(row)][row["topic"]] = row["corpus_unsupported_rate"]

    results: list[dict[str, Any]] = []
    for pair in args.pairs.split(","):
        if ":" not in pair:
            continue
        left, right = (p.strip().upper() for p in pair.split(":"))
        topics = sorted(set(by_config.get(left, {})) & set(by_config.get(right, {})))
        if not topics:
            print(f"{left}:{right} — no shared topics, skipping")
            continue
        diffs = [by_config[right][t] - by_config[left][t] for t in topics]
        results.append(summarise(f"{left} → {right}", left, right, diffs))

    ab_rows: list[dict[str, Any]] = []
    if args.revision_ab:
        paired: dict[str, dict[str, Any]] = defaultdict(dict)
        for row in load(args.revision_ab):
            paired[row["topic"]][row["arm"]] = row
        topics = [t for t, arms in paired.items() if len(arms) == 2]
        for field in ("word_growth", "unsupported_rate", "uncited_delta"):
            diffs = [
                paired[t]["no_expansion"][field] - paired[t]["baseline"][field]
                for t in topics
                if field in paired[t]["no_expansion"] and field in paired[t]["baseline"]
            ]
            if diffs:
                ab_rows.append(summarise(f"revision: {field}", "baseline", "no_expansion", diffs))

    output = "# Paired statistics\n\n## Config comparisons (corpus unsupported rate)\n\n"
    output += markdown_table(results)
    output += (
        "\n\nNegative Δ favours the right-hand config. Sign test is one-sided on the "
        "majority direction. Wilcoxon is two-sided and exact for n ≤ "
        f"{WILCOXON_EXACT_MAX_N}. Bootstrap: {BOOTSTRAP_RESAMPLES} resamples, seed {BOOTSTRAP_SEED}.\n"
    )
    if ab_rows:
        output += "\n## Revision A/B (identical inputs, temperature 0)\n\n" + markdown_table(ab_rows) + "\n"

    print(output)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(output, encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()