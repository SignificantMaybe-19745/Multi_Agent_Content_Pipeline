"""Generate the figures for the write-up from frozen result files."""

from __future__ import annotations
import textwrap

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"A": "#d62728", "B": "#ff7f0e", "C": "#2ca02c", "D": "#1f77b4", "E": "#9467bd", "F": "#8c564b"}
FIG_DPI = 150


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ablation results")
    parser.add_argument("--grid", default="data/runs/grid.jsonl")
    parser.add_argument("--baseline", default="data/runs/baseline_grid.jsonl")
    parser.add_argument("--scored", default="data/eval/scored_runs.jsonl")
    parser.add_argument("--mitigation", default="data/runs/mitigation.jsonl")
    parser.add_argument("--judges", nargs="*", default=None)
    parser.add_argument("--out-dir", default="docs/figures")
    return parser.parse_args()


def load(path: str) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.exists():
        return []
    return [json.loads(l) for l in file.read_text(encoding="utf-8").splitlines() if l.strip()]


def label(row: dict[str, Any]) -> str:
    name = (row.get("config") or {}).get("config_name") or row.get("config_name") or "A_baseline"
    return name[:1].upper()


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)

    grid = load(args.grid)
    scored = load(args.scored)
    tokens = {}
    for r in grid + load(args.baseline):
        value = (r.get("metrics") or {}).get("total_tokens") or r.get("total_tokens")
        if value:
            tokens[(label(r), r.get("topic"))] = value

    by_cfg_scores: dict[str, list[float]] = defaultdict(list)
    for row in scored:
        by_cfg_scores[label(row)].append(row["corpus_unsupported_rate"])

    # Fig 1 — corpus unsupported by config, with per-topic spread
    fig, ax = plt.subplots(figsize=(7, 4))
    cfgs = sorted(by_cfg_scores)
    for i, cfg in enumerate(cfgs):
        vals = by_cfg_scores[cfg]
        ax.bar(i, sum(vals) / len(vals), color=COLORS.get(cfg, "#777"), alpha=0.75, width=0.6)
        ax.scatter([i] * len(vals), vals, s=14, color="black", zorder=3, alpha=0.6)
        ax.text(i, max(vals) + 0.03, f"{sum(vals)/len(vals):.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([f"{c}\n(n={len(by_cfg_scores[c])})" for c in cfgs])
    ax.set_ylabel("Corpus unsupported rate")
    ax.set_ylim(0, 1.0)
    ax.set_title("Grounding by configuration (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    save(fig, out_dir, "fig1_grounding_by_config.png")

    # Fig 2 — internal failure decomposition
    decomp: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in grid:
        claims = row.get("claims", [])
        if not claims:
            continue
        uncited = sum(1 for c in claims if not c.get("source_ids"))
        cited_fail = sum(1 for c in claims if c.get("source_ids") and c.get("verdict") != "SUPPORTED")
        decomp[label(row)].append((uncited, cited_fail))

    fig, ax = plt.subplots(figsize=(7, 4))
    dc = sorted(decomp)
    unc = [sum(u for u, _ in decomp[c]) / len(decomp[c]) for c in dc]
    cit = [sum(f for _, f in decomp[c]) / len(decomp[c]) for c in dc]
    ax.bar(dc, unc, label="Uncited sentences", color="#1f77b4")
    ax.bar(dc, cit, bottom=unc, label="Cited but unsupported", color="#d62728")
    ax.set_ylabel("Mean claims per draft")
    ax.set_title("Internal failures are mostly citation discipline")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, out_dir, "fig2_failure_decomposition.png")

    # Fig 3 — cost vs grounding
    
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cfg in sorted(by_cfg_scores):
        pts = [(tokens.get((cfg, r["topic"])), r["corpus_unsupported_rate"])
               for r in scored if label(r) == cfg]
        pts = [(x, y) for x, y in pts if x]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=28, alpha=0.6, color=COLORS.get(cfg, "#777"), label=cfg)
        ax.scatter([sum(xs)/len(xs)], [sum(ys)/len(ys)], s=160, marker="X",
                   color=COLORS.get(cfg, "#777"), edgecolor="black", zorder=4)
    ax.set_xlabel("Total tokens (incl. fixture research cost)")
    ax.set_ylabel("Corpus unsupported rate")
    ax.set_title("Cost vs grounding ")
    ax.legend(title="config", fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, out_dir, "fig3_cost_vs_grounding.png")

    # Fig 4 — judge win rates
    judge_files = args.judges or sorted(str(p) for p in Path("data/eval").glob("judged_*.jsonl"))
    if judge_files:
        pairs = ["A:F", "C:F"]
        judge_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / max(1, len(judge_files))
        for j, path in enumerate(judge_files):
            rows = load(path)
            name = Path(path).stem.replace("judged_", "")
            color = judge_colors[j % len(judge_colors)]
            for k, pair in enumerate(pairs):
                left, right = pair.split(":")
                sub = [r for r in rows if {r["left"], r["right"]} == {left, right}]
                if not sub:
                    continue
                right_wins = sum(1 for r in sub if r["winner_config"] == right)
                xpos = k + (j - (len(judge_files) - 1) / 2) * width
                ax.bar(xpos, right_wins / len(sub), width, label=name if k == 0 else None,
                       color=color, alpha=0.9)
                ax.text(xpos, right_wins / len(sub) + 0.02,
                        f"{right_wins}/{len(sub)}", ha="center", fontsize=8)
        ax.axhline(0.5, linestyle="--", color="black", alpha=0.5)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([f"{p.split(':')[1]} win rate vs {p.split(':')[0]}" for p in pairs])
        ax.set_ylabel("Win rate")
        ax.set_ylim(0, 1.0)
        ax.set_title("Blind prose-quality judging (order-swapped)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        save(fig, out_dir, "fig4_judge_win_rates.png")

    # Fig 5 — revision word growth, before vs mitigation
    mit = load(args.mitigation)
    if mit:
        before = {r["topic"]: r for r in grid if label(r) == "F"}
        topics, b_growth, a_growth = [], [], []
        for row in mit:
            if label(row) != "F" or row["topic"] not in before:
                continue
            snaps_b = sorted(before[row["topic"]]["round_snapshots"], key=lambda s: s["round"])
            snaps_a = sorted(row["round_snapshots"], key=lambda s: s["round"])
            topics.append(row["topic"][:28])
            b_growth.append(len(snaps_b[-1]["draft"].split()) - len(snaps_b[0]["draft"].split()))
            a_growth.append(len(snaps_a[-1]["draft"].split()) - len(snaps_a[0]["draft"].split()))
        if topics:
            fig, ax = plt.subplots(figsize=(7, 4))
            x = range(len(topics))
            ax.bar([i - 0.2 for i in x], b_growth, 0.4, label="before", color="#d62728")
            ax.bar([i + 0.2 for i in x], a_growth, 0.4, label="after fix", color="#2ca02c")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(list(x))
            ax.set_xticklabels(topics, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Word growth across revision rounds")
            ax.set_title("Mitigation: revision no longer expands the draft")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            save(fig, out_dir, "fig5_mitigation_growth.png")

    # Fig 6 — paired revision A/B on identical inputs
    ab = load("data/eval/revision_ab.jsonl")
    if ab:
        paired: dict[str, dict[str, Any]] = defaultdict(dict)
        for row in ab:
            paired[row["topic"]][row["arm"]] = row
        topics = [t for t, arms in paired.items() if len(arms) == 2]
        if topics:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            x = range(len(topics))
            panels = (
                (axes[0], "word_growth", "Word growth across one revision"),
                (axes[1], "unsupported_rate", "Unsupported rate (internal, cited-source scope)"),
            )
            for ax, field, title in panels:
                base = [paired[t]["baseline"].get(field, 0) for t in topics]
                fixed = [paired[t]["no_expansion"].get(field, 0) for t in topics]
                ax.bar([i - 0.2 for i in x], base, 0.4, label="expansion allowed", color="#d62728")
                ax.bar([i + 0.2 for i in x], fixed, 0.4, label="expansion forbidden", color="#2ca02c")
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_xticks(list(x))
                ax.set_xticklabels(
                    ["\n".join(textwrap.wrap(t, 20)) for t in topics], fontsize=7
                )
                ax.set_title(title, fontsize=10)
                ax.grid(axis="y", alpha=0.3)
                ax.legend(fontsize=8)
            fig.suptitle("Controlled revision A/B — identical draft, claims and fixture, temperature 0")
            save(fig, out_dir, "fig6_revision_ab.png")

    print("\nDone.")


if __name__ == "__main__":
    main()