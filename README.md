# Grounded Content Pipeline

A LangGraph multi-agent system that writes technical articles from live web evidence, verifies every sentence against its sources, and is instrumented well enough to prove when it fails.

Six configurations, ten held-out topics, frozen evidence fixtures, two independent grounding metrics, blind cross-family prose judging, and a hand-graded validation of the verifier itself.

---

## Results at a glance

| Finding | Number |
|---|---|
| Claims verifiable from the retrieved corpus | **31% → 88%** (corpus-scoped; not a truth measure) |
| Editor loop without research | **No effect** (0.72 vs 0.69 unverifiable) |
| Cost of the editor at comparable round budget | **F uses +37% tokens vs C, with worse grounding** |
| Revision improved grounding | **4/10 (2 rounds), 5/10 (3 rounds)** — a coin flip |
| Baseline prose quality vs full pipeline | **Baseline wins 19/20 and 17/20** blind comparisons |
| Diagnosed revision defect, controlled fix | **0.295 → 0.188 unsupported**, 4/5 topics (p ≈ 0.19) |

Three of those are negative results. They are the point.

**Read this first:** "unsupported" means *not verifiable from the ten retrieved sources*, not *false*. The single-prompt baseline never saw the corpus, so its parametric claims are penalised by construction. The headline measures verifiability — the right product requirement for a cited article — and not factual accuracy. No live-web truth check has been performed.

---

## Table of contents

- [What this is](#what-this-is)
- [Architecture](#architecture)
- [The measurement problem](#the-measurement-problem)
- [Evidence pipeline](#evidence-pipeline)
- [Experimental setup](#experimental-setup)
- [Results](#results)
  - [Grounding by configuration](#1-grounding-by-configuration)
  - [What "unsupported" actually means](#2-what-unsupported-actually-means)
  - [Cost versus grounding](#3-cost-versus-grounding)
  - [Prose quality](#4-prose-quality-the-tradeoff)
  - [The revision defect and its fix](#5-the-revision-defect-and-a-controlled-fix)
  - [Statistics](#6-statistics)
- [Validating the instruments](#validating-the-instruments)
- [What didn't work](#what-didnt-work)
- [Limitations](#limitations)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Configuration reference](#configuration-reference)
- [Testing](#testing)
- [Future work](#future-work)

---

## What this is

A content generator whose factual claims are checked against retrieved sources before publication, wrapped in an evaluation harness that measures whether the checking actually helps.

**Stack:** Python 3.12 · LangGraph · LangChain · Pydantic v2 · NVIDIA NIM (Nemotron, MiniMax) · Tavily · SQLite · Langfuse · Streamlit · pytest

The interesting engineering is not the agent graph. It is the measurement: separating *citation discipline* from *verifiability*, freezing evidence so configurations are comparable, and hand-grading the verifier to find out when the instrument — not the writer — is wrong.

**What it is not:** a truth oracle. It verifies that a claim is supported by the retrieved corpus. If a source is wrong, a grounded pipeline faithfully reproduces the error. One verified claim in this study asserts that relational databases stop scaling around one million rows, because a vendor blog says so. The system correctly marked it SUPPORTED.

---

## Architecture

```mermaid
flowchart TD
    IN["topic · platform · config"] --> R

    R["<b>researcher</b><br/>query generation → Tavily raw page fetch<br/>near-duplicate removal → passage ranking → brief"]
    R --> W["<b>writer</b><br/>draft grounded in ranked passages<br/>every factual sentence carries [S#]"]

    W --> E["<b>editor</b><br/>clarity · density · structure · tone_fit<br/>must_fix + suggestions"]
    W --> F["<b>fact-checker</b><br/>sentence claims → per-claim evidence<br/>SUPPORTED / UNSUPPORTED / CONTRADICTED"]

    E --> RT{"<b>router</b><br/>pure decision function"}
    F --> RT

    RT -->|revise| W
    RT -->|accept · plateau · max_rounds · failed| FIN["<b>finalize</b><br/>best-round selection"]
    FIN --> OUT["draft · verdicts · metrics · trace"]

    FIX[("fixture<br/>frozen sources + full_text")] -.->|no search, no LLM| R
    RT -.-> SNAP[("round snapshots")]
    SNAP -.-> FIN

    style R fill:#e8f4ea,stroke:#2ca02c
    style W fill:#e6f0fa,stroke:#1f77b4
    style E fill:#fdf0e6,stroke:#ff7f0e
    style F fill:#faeaea,stroke:#d62728
    style RT fill:#f0eafa,stroke:#9467bd
    style FIX fill:#f5f5f5,stroke:#888,stroke-dasharray: 4 3
```

| Node | Responsibility | LLM calls | Failure behaviour |
|---|---|---|---|
| `researcher` | Queries, raw page retrieval, dedup, evidence selection, brief | 2 | Raises below 3 sources; loads fixture when configured |
| `writer` | Initial draft or surgical revision | 1 per round | Empty output falls back to previous draft |
| `editor` | Four-axis prose review, structured output | 1 per round | Falls back to heuristic scoring, flagged in warnings |
| `fact_checker` | Claim extraction, per-claim verification, quote check | 1 per batch | Per-claim `UNSUPPORTED` with an error-prefixed reason |
| `router` | Pure function over state → action + reason | 0 | Cannot fail; unit-tested |
| `finalize` | Selects the best round, not the last | 0 | Disqualifies empty and claim-less snapshots |

Each node catches its own exceptions, records a `NodeMetric`, and returns a partial state update. A failure in any node short-circuits the graph to `finalize`, which still ships the best completed round.

| Layer | Tooling |
|---|---|
| Orchestration | LangGraph `StateGraph` with conditional routing and parallel fan-out |
| Models | NVIDIA NIM (generation and judging), Groq and Gemini as optional providers |
| Retrieval | Tavily raw-page search, SQLite cache, stdlib BM25 passage ranking |
| Validation | Pydantic v2 structured outputs and state schemas |
| Observability | Langfuse traces, per-node token and latency metrics |
| Analysis | pandas, SciPy-style exact tests, matplotlib figures |
| Demo | Streamlit replay app over exported run JSON |
| Quality | pytest (offline), ruff |

### Best-round selection

Revision does not monotonically improve output, so the pipeline ships the best round rather than the last one. Snapshots are ranked by:

```
(validity_penalty, contradicted_count, unsupported + uncited, −editor_score, round)
```

`validity_penalty` disqualifies empty drafts and rounds where the fact-checker ran but produced no claims. Without it, an empty draft scores zero unsupported claims and wins — a degenerate optimum that shipped a blank article during development before the guard was added.

Ties break toward the **earliest** round. This matters when reading §3: a run that "selected round 1" may have tied, not regressed.

This selection turned out to carry most of the pipeline's reliability. See [§5](#5-the-revision-defect-and-a-controlled-fix).

---

## The measurement problem

A single "unsupported rate" hides two different failures. This project reports two metrics.

| Metric | Question | Scope |
|---|---|---|
| `unsupported_rate` | Is this claim supported by **the sources it cites**? | Internal; drives the router |
| `corpus_unsupported_rate` | Is this claim supported by **any source in the frozen corpus**? | External; used for all cross-config comparisons |

The internal metric penalises citing the wrong source even when another source supports the claim. The external metric retrieves the top-4 candidate sources per claim and asks whether the corpus supports it at all.

**Why both matter.** On a controlled comparison, the internal rate moved 44 points while the external rate moved 12. Roughly 80% of the apparent improvement was citation discipline, not verifiability. Reporting only the internal number would have overstated the effect by about four times.

The external metric is the **only one defined for every configuration**, including ungrounded ones — a single-prompt baseline cites nothing, so its internal rate is a meaningless 1.0. Looseness does not act symmetrically across configurations, so it is **not** a guaranteed-conservative comparison.

---

## Evidence pipeline

The failure that motivated this layer: the writer received 600 characters per source while the verifier received the first 700 characters of the same snippet. The writer read the body; the verifier read the abstract. A claim about HaluEval's 35,000 samples was marked UNSUPPORTED because that number appeared on the page but never reached the verifier.

Measured at the time: **7 of 10 sources were truncated at the cap**, with page text of 4.5k–20k characters available and 430–698 characters delivered.

```mermaid
flowchart LR
    A["Tavily<br/>include_raw_content=True"] --> B["clean_page_text<br/>collapse whitespace, drop chrome<br/>preserve paragraph breaks, cap 20k"]
    B --> C["split_passages<br/>~500 chars, sentence-aware<br/>junk + duplicate filtering"]
    C --> D["BM25 + number/acronym boost<br/>query = topic (writer)<br/>query = claim text (verifier)"]
    D --> E["select under budget<br/>returned in page order"]
    E --> F["per-claim block<br/>own cited sources only"]
    F --> G["verdict"]
    G --> H["quote check<br/>normalised + anchored fuzzy match"]
```

Design decisions worth noting:

- **Cleaning preserves paragraph breaks.** Collapsing all whitespace would destroy the boundaries that passage splitting needs.
- **Ranking is deterministic and LLM-free.** Hand-written BM25 over the passages of a single page, with additive boosts for query numbers and acronym/mixed-case tokens (`HNSW`, `efSearch`, `nprobe`). Ties break on page index.
- **Per-claim evidence isolation.** Before this, a batch pooled every source cited by any claim, so a claim could pass on evidence from a source it never cited.
- **Two modes, one interface.** `evidence_mode="excerpt"` reproduces the legacy first-N-characters behaviour, enabling a controlled A/B on identical fixtures.
- **`full_text` is excluded from serialisation.** It lives in memory and fixtures only, never in run JSONL. Fixture writers inject it explicitly.

### The quote guardrail, and why it was demoted

The verifier returns a supporting quote. Code checks that the quote appears in the cited source text, normalising case, whitespace, and typographic quotes/dashes, with a `difflib` fallback anchored on the longest common substring (threshold 0.9).

Initially a failed check **downgraded the verdict to UNSUPPORTED**. Hand-grading showed this was wrong in **4 out of 4 cases** — the model paraphrased its quote while correctly judging the claim. The guardrail conflated two properties:

- *Is the claim supported?* — semantic entailment; paraphrase is fine.
- *Is the quote verbatim?* — string provenance; a separate concern.

It now annotates `quote_verified` and leaves the verdict intact. Quote-discipline failures are reported separately as `quote_failures`.

---

## Experimental setup

### Configurations

| Config | Researcher | Writer | Editor | Fact-checker | Max rounds |
|---|:-:|:-:|:-:|:-:|:-:|
| **A** | — | single prompt | — | — | 1 |
| **B** | — | ✓ | ✓ | — | 3 |
| **C** | ✓ | ✓ | — | ✓ | 3 |
| **D** | ✓ | ✓ | ✓ | ✓ | 1 |
| **E** | ✓ | ✓ | ✓ | ✓ | 2 |
| **F** | ✓ | ✓ | ✓ | ✓ | 3 |

A runs outside the graph as a single prompt. B isolates critique without evidence. C isolates evidence without critique. D/E/F vary the round budget.

### Frozen fixtures

Every configuration sees byte-identical evidence. `build_fixtures` runs the researcher once per topic and stores queries, sources **including `full_text`**, the brief, and the original research cost. When a fixture is loaded, the researcher makes **zero search calls and zero LLM calls**, and the original research cost is recorded under a separate `researcher_origin` metric so totals stay comparable across configurations.

Without this, every comparison is confounded: two runs of the same topic retrieve different sources.

### Topics

Ten held-out topics, chosen for backend/systems depth and never used for prompt development:

```
How idempotency keys prevent duplicate payments
Why database connection pooling breaks under serverless load
How backpressure works in streaming pipelines
Why LLM inference batching improves GPU utilization
How distributed tracing identifies latency bottlenecks
Why cache invalidation strategies fail at scale
How rate limiting algorithms differ in burst handling
Why schema migrations require expand-and-contract
How retrieval chunking strategy affects RAG accuracy
Why observability needs structured logs over metrics alone
```

Three additional topics were used for development and are excluded from the reported tables.

### Models

| Role | Model | Provider |
|---|---|---|
| Generation (all agents) | `nvidia/nemotron-3-ultra-550b-a55b` | NVIDIA NIM |
| Judge, arm 1 | Nemotron variant (same family) | NVIDIA NIM |
| Judge, arm 2 | MiniMax M3.1 Flash (different family) | NVIDIA NIM |

All generation runs used a single provider and a single model, so model capability is held constant across configurations. Verify with:

```bash
python -c "
import json, collections
c = collections.Counter()
for l in open('data/runs/grid.jsonl'):
    for m in json.loads(l).get('metrics', {}).get('models_used', []): c[m] += 1
print(dict(c))"
```

---

## Results

<!-- Tables below are generated. Regenerate with:
     python -m scripts.analyze_grid --grid data/runs/grid.jsonl data/runs/baseline_grid.jsonl
     then copy data/eval/results_tables.md verbatim. Do not hand-edit numbers. -->

### 1. Grounding by configuration

![Corpus unsupported rate by configuration, with per-topic points](docs/figures/fig1_grounding_by_config.png)

*Fraction of sentence-level claims not verifiable from any source in the frozen corpus. Bars are means; black points are individual topics.*

| Config | n | Mean | Median |
|---|:-:|---|---|
| A — single prompt | 9 | **0.686** | 0.677 |
| B — writer + editor | 10 | **0.725** | 0.749 |
| C — research + fact-check | 10 | **0.121** | 0.056 |
| D — full, 1 round | 10 | 0.198 | 0.105 |
| E — full, 2 rounds | 10 | 0.218 | 0.226 |
| F — full, 3 rounds | 10 | 0.189 | 0.170 |

**Evidence, not critique, produces verifiability.** A → C moves corpus-verifiable claims from 31% to 88%. B ≈ A: an editor loop with no sources does nothing, and is nominally worse.

**C has the best mean.** But the ordering among C/D/E/F is not stable: by **median**, D (0.105) beats F (0.170) and rivals C (0.056). Means and medians disagree because a few bad topics dominate. Treat C > D/E/F as suggestive, not established — see [Statistics](#6-statistics).

Run-to-run variance on identical fixtures was measured at roughly 5 points, so the A/B → C/D/E/F separation is far above noise. The within-group differences are not.

### 2. What "unsupported" actually means

![Decomposition of internal failures into uncited sentences and cited-but-unsupported claims](docs/figures/fig2_failure_decomposition.png)

*Mean claims per draft, split by failure mode. A and B are omitted: they produce no citations, so the internal decomposition is undefined.*

| Config | Uncited sentences | Cited but unsupported | Total |
|---|---|---|---|
| C | 3.1 | 1.9 | 5.0 |
| D | 6.6 | 4.3 | 10.9 |
| E | 7.5 | 5.3 | 12.8 |
| F | 6.1 | 4.0 | 10.1 |

**Most internal failures are missing citations, not unverifiable facts.** In the worst observed run, 37 of 40 unsupported claims had no citation at all; only 3 cited claims failed verification.

A controlled evidence-mode A/B on one fixture makes the split explicit:

| Evidence mode | Claims | Internal rate | Corpus rate | Citation-discipline failures |
|---|:-:|---|---|---|
| `excerpt` (legacy) | 42 | 0.833 | 0.262 | **24** |
| `passages` | 28 | 0.393 | 0.143 | **7** |

The internal rate fell 44 points. The corpus rate fell 12. The difference is citation discipline.

A recurring writer behaviour: **citation front-loading** — cite the topic sentence of a section, then elaborate for five sentences without tags. This is systematic, not random, and accounts for most of the uncited mass.

### 3. Cost versus grounding

![Scatter of total tokens against corpus unsupported rate, with configuration centroids](docs/figures/fig3_cost_vs_grounding.png)

*Per-topic points with configuration centroids marked. Totals include the fixture's original research cost so configurations remain comparable.*

| Config | Mean tokens | Mean wall clock* | Mean rounds | Selected round | Earlier round selected |
|---|---|---|---|---|---|
| A | 1,300 | 45.6 s | 1.0 | 1.0 | 0/9 |
| B | 15,307 | 236.2 s | 1.9 | 1.0 | **9/10** |
| C | 28,185 | 180.9 s | 2.7 | 2.5 | 2/10 |
| D | 21,957 | 148.0 s | 1.0 | 1.0 | 0/10 |
| E | 31,785 | 236.9 s | 2.0 | 1.5 | **5/10** |
| F | 38,720 | 243.3 s | 3.0 | 2.0 | **7/10** |

\* Wall clock includes provider queueing and deliberate request pacing, not just compute. A 1.3k-token baseline call taking 45 s is almost entirely pacing.

**C uses 27% fewer tokens than F** (equivalently, F uses 37% more than C) with better mean grounding, at a comparable round budget (2.7 vs 3.0).

Grounding is not free — C costs roughly 22× the single-prompt baseline.

**B selects round 1 in 9 of 10 runs.** With no fact-checker, selection ranks purely on editor score, so the editor scored its revisions **no higher** than the original in 9 of 10 runs. Ties break toward the earliest round, so this is an upper bound on regression, not a count of strict regressions.

### 4. Prose quality: the tradeoff

![Blind pairwise judge win rates across two model families](docs/figures/fig4_judge_win_rates.png)

*F's win rate against A and against C. 20 judgements per pair: 10 topics × 2 orderings. Dashed line is parity.*

Protocol: citation tags stripped from both drafts, config identity hidden, presentation order swapped, judge instructed to score prose only and to assume equal factual accuracy.

| Comparison | MiniMax M3.1 Flash | Nemotron |
|---|---|---|
| F wins vs A | **1/20** | **3/20** |
| F wins vs C | 10/20 | 9/20 |

Judging reads *generated drafts* (10 baseline topics); scoring covers 9. That is why the denominator is 20 while config A's scored n is 9.

Two conclusions, consistent across model families:

1. **C vs F is a coin flip.** The editor buys no measurable prose quality at n=20 judgements. Combined with §1 and §3, C is preferable to F on cost and mean grounding, with no detected quality difference.
2. **The single-prompt baseline writes better prose** — 95% and 85% win rates against the full pipeline.

The second result is the honest headline. This pipeline trades readability for verifiability. The grounded writer produces citation-interrupted, source-shaped prose; the free-writing baseline produces smoother text that is roughly 69% unverifiable from the corpus.

**Confound not controlled:** draft length. Baseline drafts are substantially shorter, and shorter, tighter prose tends to win on clarity and density regardless of grounding. The judge was told not to reward length; that instruction is not a control. A matched-length baseline is outstanding. See [Limitations](#limitations).

### 5. The revision defect and its fix

Revision was expected to improve output monotonically. It did not:

| Config | Runs where unsupported count fell | Mean Δ to selected round | Mean Δ to last round | Earlier round selected |
|---|---|---|---|---|
| E | 4/10 | −1 claim | *(generated)* | 5/10 |
| F | 5/10 | −2 claims | *(generated)* | 7/10 |

**The selected-round delta is bounded ≤ 0 by construction** — selection picks the minimum. The last-round delta is the unbiased measure of the revision operator, and is emitted by `analyze_grid`. Even when allowed to cherry-pick the best round, revision improved grounding in only 4/10 and 5/10 runs.

**Diagnosis.** The first hypothesis — full-draft regeneration destroying unflagged text — was falsified by measurement: sentence preservation between first and last round averaged 84% (E) and 74% (F). The writer was largely surgical.

Measuring *additions* rather than preservation found the actual mechanism:

| Run | Sentences removed | Sentences added | Word growth |
|---|:-:|:-:|:-:|
| F, cache invalidation | 4 | **53** | 935 → 1341 |
| F, rate limiting | 3 | **23** | 663 → 1059 |
| F, observability | 7 | 15 | 504 → 816 |

Across 20 multi-round runs, **18 grew**, by a mean of +72 words (E) and +193 words (F).

**Cause.** `_editor_notes` fed the editor's `must_fix` *and* `suggestions` into the revision prompt. Suggestions are requests to add content — "add a table summarising trade-offs", "include a section on metric choice" — and the heuristic path adds "expand to 700–1200 words". The writer received two conflicting instructions: fix eight flagged claims, and add three new sections. It obeyed both. New sections arrived uncited.

Corroboration: every draft starting below ~700 words grew heavily; the two runs with zero growth started at 989 and 724 words, already inside the platform's target band.

**This confounds the C-vs-F comparison in §1.** C's router only revises on claim problems. F also revises on editor score — and those were the revisions that expanded. So C vs F largely measures the expansion defect, not the editor's intrinsic value. An **F-fixed arm** (same config, expansion forbidden) is required to separate them and is reported separately when complete.

**Fix.** Three changes: filter expansion requests out of revision notes, add an explicit do-not-lengthen rule, and reject any revision that increases the uncited-sentence count.

**Controlled validation.** Rather than re-running the pipeline (which regenerates round 1 at temperature 0.3 and confounds the comparison), the revision operator was replayed on identical saved state: same round-1 draft, same flagged claims, same editor feedback, same fixture, temperature 0. Only the revision prompt differs.

| Measure | Expansion permitted | Expansion forbidden | Paired wins | Sign test p |
|---|---|---|---|---|
| Word growth | **+121.4** | **−13.8** | **5/5** | **0.031** |
| Unsupported rate | **0.295** | **0.188** | **4/5** | 0.19 |
| Uncited-sentence change | −1.4 | −2.8 | 3/5 | 0.50 |

![Paired revision A/B: word growth and unsupported rate per topic](docs/figures/fig6_revision_ab.png)

*Five topics, identical inputs, temperature 0. Left: word growth. Right: internal (cited-source) unsupported rate after one revision.*

**The word-growth result is significant; the grounding gain is not.** 5/5 is p = 0.031; 4/5 is p ≈ 0.19. The mechanism is confirmed, the benefit is suggestive.

The code-level rejection guard never fired in either arm (0/5), so the prompt change alone produced the effect. The guard remains as insurance, not as a claimed contribution.

**Multi-round evidence (n=3, not controlled).** A full-pipeline F re-run with the fix on three topics eliminated growth:

![Word growth across revision rounds, before and after the fix](docs/figures/fig5_mitigation_growth.png)

*+406 / +396 / +312 words before → 0 / −76 / −103 after. Initial drafts differ between arms, so unsupported rates are not comparable here; this is evidence the fix holds across multiple rounds, not a controlled rate comparison.*

**Status:** post-hoc experiment. The defect was found by inspecting test-set results and the fix was validated on 5 of the same 10 topics. It is reported separately and is not folded into the main table. Confirmation on fresh topics is outstanding.

### 6. Statistics

n = 10 topics per configuration. Per-topic differences are paired by topic; bootstrap CIs use 10,000 resamples; sign tests are one-sided exact; Wilcoxon signed-rank is exact by enumeration for n ≤ 20.

# Paired statistics

## Config comparisons (corpus unsupported rate)

| Comparison | n | Mean Δ (right − left) | 95% CI | Right better | Left better | Ties | Sign p (1-sided) | Wilcoxon p (2-sided) |
|---|:-:|---|---|:-:|:-:|:-:|---|---|
| A → C | 10 | -0.5676 | [-0.665, -0.4606] | 10 | 0 | 0 | 0.001 | 0.002 |
| A → F | 10 | -0.4994 | [-0.6047, -0.4063] | 10 | 0 | 0 | 0.001 | 0.002 |
| C → F | 10 | 0.0682 | [-0.0016, 0.1407] | 5 | 5 | 0 | 0.623 | 0.2324 |
| D → F | 10 | -0.0103 | [-0.1118, 0.0847] | 4 | 6 | 0 | 0.377 | 0.9219 |
| E → F | 10 | -0.0285 | [-0.0921, 0.0322] | 7 | 2 | 1 | 0.1719 | 0.3594 |

Negative Δ favours the right-hand config. Sign test is one-sided on the majority direction. Wilcoxon is two-sided and exact for n ≤ 20. Bootstrap: 10000 resamples, seed 42.

## Revision A/B (identical inputs, temperature 0)

| Comparison | n | Mean Δ (right − left) | 95% CI | Right better | Left better | Ties | Sign p (1-sided) | Wilcoxon p (2-sided) |
|---|:-:|---|---|:-:|:-:|:-:|---|---|
| revision: word_growth | 5 | -135.2 | [-181.8, -88.6] | 5 | 0 | 0 | 0.0312 | 0.0625 |
| revision: unsupported_rate | 5 | -0.1071 | [-0.1871, -0.0104] | 4 | 1 | 0 | 0.1875 | 0.1875 |
| revision: uncited_delta | 5 | -1.4 | [-3.2, 0.2] | 3 | 1 | 1 | 0.5 | 0.375 |


---

## Validating the instruments

A metric is only useful if it agrees with a human applying the same standard. The verifier was hand-graded under a blind protocol: the claim and its reconstructed evidence are shown, the human labels it, and only then is the verifier's verdict revealed.

Evidence shown to the grader is rebuilt with the same selection code and budgets the verifier used, with `full_text` rejoined from the fixture — otherwise the human grades different evidence than the instrument saw.

### Session 1

| Stratum | Agreement | Cohen's κ |
|---|---|---|
| LLM verdicts | **13/15 = 86.7%** | 0.444 |
| Quote-guardrail overrides | **0/4 = 0%** | 0.000 |
| Combined | 13/19 = 68.4% | 0.174 |

Six disagreements, **all in the same direction**: the verifier stricter than the human, zero cases looser. The LLM verifier was substantially reliable; the code guardrail was wrong every time. That result drove the demotion described in [Evidence pipeline](#the-quote-guardrail-and-why-it-was-demoted).

### Session 2 — annotator drift

A second session on the same instrument produced 5/10 agreement and **κ = −0.190**, with four disagreements now in the *opposite* direction.

Reviewing the labels suggested the human had changed standards between sessions: session 1 accepted paraphrase, session 2 required lexical matching. One disputed claim was a direct paraphrase of a verbatim sentence in the evidence.

**That review happened after seeing the verifier's verdicts and is therefore contaminated.** The defensible number is the raw **5/10**. A clean blind regrade with the fixed rubric is outstanding; no corrected agreement figure is claimed.

What survives is the observation that the same instrument produced κ = 0.444 and κ = −0.190 in two sessions, which is why the grader now prints a fixed rubric before every claim. Intra-annotator reliability is as much a threat as inter-annotator reliability, and easier to miss.

κ on 10–15 mostly-UNSUPPORTED items is unstable; raw agreement with an interval is the more honest summary at this sample size.

---

## What didn't work

Recorded because these shaped the design more than the successes did.

**A coverage bug voided an early result.** The fact-checker capped claims at 30 and checked the first N sentences. Coverage was computed over *cited source IDs*, so a draft citing S1–S2 early showed `coverage=1.0` while S3–S10 were never examined. An entire config-E run reporting `unsupported_rate=0.0` was invalid. Fixed by switching to deterministic sentence-level extraction and raising the cap; the void run is excluded from all tables.

**The editor and fact-checker had opposed objectives.** The editor's citation-discipline note originally instructed the writer to *trim* inline citations to improve readability. The fact-checker required them. The incentive inversion was removed, but the residual conflict — density and structure rewarding elaboration — persists and is the mechanism behind §5.

**An empty draft won best-round selection.** Zero claims read as zero unsupported claims. A revision that returned an empty string overwrote a good article and was selected as the best round. Fixed with a validity penalty in the ranking key and a guard that never accepts an empty revision.

**Request-level rate limiting was insufficient.** Groq's free tier limits *tokens* per minute, not requests. Spacing calls could not prevent a 429 when a single prompt consumed most of the minute's budget. Fixed with a sliding-window token budget that blocks before dispatch, plus same-model retry after parsing the provider's retry-after hint. The writer's revision path had been bypassing the resilient invocation helper entirely.

**The abbreviation splitter manufactured claims.** `vs.`, `e.g.`, and `i.e.` triggered sentence boundaries, turning one sentence into two fragments and inflating the unsupported count. Fixed by requiring the next token to start a sentence.

**Truncated evidence inflated the unsupported rate.** 7 of 10 sources were clipped at 1,200 characters while the pages held 4.5k–20k. Correct claims were marked UNSUPPORTED because the supporting passage was never retrieved. This motivated the entire evidence layer.

**A guardrail I added was wrong 4/4 times.** See above. It shipped, was measured, and was demoted.

---

## Limitations

Stated plainly, because several of them bound the claims above.

- **The corpus metric measures verifiability, not truth.** Claims are checked against ten retrieved sources. Config A never saw the corpus, so its parametric claims are penalised by construction. Part of the A → C gap is built into the metric. No live-web truth check has been performed on flagged baseline claims.
- **C vs F is confounded with the expansion defect.** C's router revises only on claim problems; F also revises on editor score, and those revisions expanded. The F-fixed arm needed to separate them is outstanding.
- **Length confound in the prose result.** Baseline drafts are shorter. The A-beats-F judging result is not length-controlled.
- **No inferential statistics in the first draft of this study.** Paired CIs and exact tests are now reported; within-group orderings among C/D/E/F are not supported.
- **One judge shares the generator's model family.** MiniMax M3.1 Flash provides cross-family validation and both agree, but a third family would be stronger.
- **Judge agreement is unmeasured.** The verifier has been hand-graded; the judge has not.
- **Annotator drift, uncorrected.** Session 2's raw agreement is 5/10 and the post-hoc relabelling is contaminated. A clean blind regrade and a second annotator are outstanding.
- **n = 10 topics, one platform, one generation model.** LinkedIn and cross-provider generalisation are untested.
- **Config A has n = 9 scored.** One baseline cell was generated but not scored; the missing cell is not imputed.
- **Corpus scoring is retrieval-bounded.** The external metric checks the top-4 retrieved sources per claim. If the supporting source ranks fifth, a verifiable claim scores unsupported.
- **Claim truncation on long drafts.** Some drafts exceed the claim cap; rates for those cells are computed over a prefix. Config B was re-scored at a higher cap.
- **Grounding is not truth.** The system reproduces source errors faithfully.
- **Post-hoc mitigation.** The revision fix was developed after seeing test results and validated on a subset of the same topics.
- **Provider nondeterminism.** Temperature 0 reduces but does not eliminate sampling variance.
- **Wall clock includes pacing.** Latency figures are not a measure of model speed.

---

## Reproducing the results

### Requirements

- Python 3.12
- NVIDIA NIM API key (generation and judging)
- Tavily API key (research)
- Langfuse keys (tracing; expected by the invocation helper)

```bash
git clone <REPO_URL>
cd grounded-content-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in keys
```

### Run one article

```bash
PROVIDER=nvidia python -m scripts.run_pipeline \
  --topic "How backpressure works in streaming pipelines" \
  --platform medium --config F
```

### Reproduce the full study

```bash
# 1. Freeze evidence for the held-out topics
PROVIDER=nvidia python -m scripts.build_fixtures --topics-file data/topics_grid.txt

# 2. Single-prompt baseline on the same topics and platform
while IFS= read -r t; do
  [ -z "$t" ] && continue
  case "$t" in \#*) continue ;; esac
  PROVIDER=nvidia python -m scripts.baseline "$t" --platform medium \
    --provider nvidia --out data/runs/baseline_grid.jsonl
done < data/topics_grid.txt

# 3. Ablation grid — resumable; re-run the same command to continue
PROVIDER=nvidia python -m scripts.run_grid \
  --topics-file data/topics_grid.txt --provider nvidia --score

# 4. Aggregate (emits data/eval/results_tables.md)
python -m scripts.analyze_grid \
  --grid data/runs/grid.jsonl data/runs/baseline_grid.jsonl

# 5. Paired statistics
python -m scripts.paired_stats --revision-ab data/eval/revision_ab.jsonl

# 6. Blind cross-family prose judging
NVIDIA_MODELS="<minimax-model-id>" PROVIDER=nvidia python -m scripts.judge_pairs \
  --pairs C:F,A:F --judge-provider nvidia --out data/eval/judged_minimax.jsonl

# 7. Controlled revision A/B on identical saved state
PROVIDER=nvidia python -m scripts.revision_ab --config F --limit 5 --verify

# 8. Figures
python -m scripts.plot_results
```

### Validate the verifier yourself

```bash
python -m scripts.grade_claims --run data/runs/grid.jsonl \
  --platform medium --config F --evidence-mode passages --sample 20
```

Blind protocol, fixed rubric, `t` option for unusable evidence, Cohen's κ, and stratification by whether the verdict came from the LLM or the code guardrail.

### Controlled evidence-mode A/B

```bash
for mode in excerpt passages; do
  PROVIDER=nvidia python -m scripts.run_pipeline \
    --topic "How vector databases work" --platform medium --config D \
    --fixture-dir data/fixtures --evidence-mode "$mode" \
    --out "data/runs/ab_${mode}.jsonl"
done
PROVIDER=nvidia python -m scripts.score_runs --runs data/runs/ab_*.jsonl
```

---

## Repository layout

Key modules:

```
agents/
  llm.py            provider chains, token-budget pacing, retry, prompt-size logging
  search.py         Tavily with raw page content, schema-versioned cache
  db.py             SQLite search cache
  evidence.py       cleaning, passage splitting, BM25 ranking, budgeted selection
  quotes.py         quote normalisation and anchored fuzzy matching
  citations.py      sentence splitting, citation extraction, uncited-claim heuristic
  researcher.py     query generation, source collection, dedup, brief
  writer.py         platform prompts, initial draft, revision message construction
  editor.py         four-axis review with heuristic fallback
  fact_checker.py   claim extraction, per-claim verification, batching, verdict cache

graph/
  config.py         PipelineConfig, presets, all numeric constants
  state.py          Pydantic state; Source.full_text excluded from dumps
  metrics.py        per-node usage capture, aggregation, pricing
  router.py         pure routing decision
  selection.py      best-round ranking with validity penalty
  nodes.py          node implementations and failure handling
  fixtures.py       frozen-evidence models and explicit full_text serialisation

scripts/
  run_pipeline.py   single run
  baseline.py       single-prompt baseline (config A)
  build_fixtures.py freeze research per topic
  run_grid.py       resumable ablation grid
  score_runs.py     external corpus scoring
  analyze_grid.py   aggregate tables + markdown emission
  paired_stats.py   bootstrap CIs, exact sign and Wilcoxon tests
  judge_pairs.py    blind order-swapped pairwise judging
  revision_ab.py    paired revision-operator experiment
  grade_claims.py   blind hand-grading with κ
  plot_results.py   figures

data/
  topics_grid.txt   held-out topics
  fixtures/         frozen evidence (includes full_text)
  runs/             generation records (never include full_text)
  eval/             scores, judgements, gradings, generated tables
docs/figures/       generated plots
tests/              offline unit tests
```

---

## Configuration reference

All numeric knobs live in `graph/config.py`. Presets are unchanged by the evidence work.

| Field | Default | Purpose |
|---|---|---|
| `evidence_mode` | `"passages"` | `"excerpt"` reproduces legacy behaviour for A/B |
| `passage_chars` | 500 | Target passage length |
| `writer_evidence_chars_per_source` | 1,200 | Initial-write budget per source |
| `writer_evidence_total_chars` | 9,000 | Initial-write total evidence budget |
| `revision_evidence_total_chars` | 6,000 | Lower than initial write; the draft is also in the prompt |
| `brief_evidence_chars_per_source` | 900 | Research-brief budget per source |
| `brief_evidence_total_chars` | 7,000 | Research-brief total budget |
| `verifier_evidence_chars_per_claim` | 1,400 | Per-claim evidence, own cited sources only |
| `max_prompt_chars` | 18,000 | Warning threshold; every call logs its size |
| `raw_page_chars_cap` | 20,000 | Stored page text per source |
| `use_trafilatura_fallback` | `False` | Optional page fetch when raw content is absent |
| `claim_extraction` | `"sentence"` | Deterministic; `"llm"` available |
| `skip_recommendations` | `False` | Excluding opinion sentences changes the metric definition |
| `fixture_path` | `None` | Frozen evidence; zero search and zero LLM calls |

Budgets are sized so a revision prompt — system + ~8k draft + flagged claims + evidence — stays inside `max_prompt_chars`. Every invocation logs its prompt size and warns on breach.

Rate limiting is handled centrally: a process-wide minimum request interval, a sliding 60-second token window sized from the provider's limit, and same-model retry using the provider's retry-after hint before falling through the model chain.

---

## Testing

```bash
python -m pytest -q
ruff check agents graph scripts
```

The suite runs offline: no network, no real LLM calls. Coverage includes passage splitting and budget enforcement, ranking determinism, cache-key schema versioning, near-duplicate detection, per-claim evidence isolation, quote normalisation and fuzzy matching, fixture round-trips including `full_text`, zero-call fixture loading, and the guarantee that `full_text` never appears in a run JSONL line.

---

## Future work

Ordered by expected value.

1. **F-fixed arm on all 10 topics plus fresh topics.** Separates the editor's effect from the expansion defect and removes the post-hoc concern.
2. **Live-web truth check on flagged baseline claims.** Establishes how much of the corpus-metric gap is verifiability versus actual error.
3. **Length-controlled prose judging.** A matched-word-count baseline, or length as a covariate.
4. **Clean blind regrade with a second annotator.** 30 fresh claims, fixed rubric, inter-annotator κ.
5. **Hand-grade the judge.** The verifier has been validated; the judge has not.
6. **Replace-or-delete revision.** Emit per-claim patches rather than a full draft; verify unflagged sentences are preserved byte-for-byte.
7. **Cross-provider generation.** Hold evidence fixed, vary the generator.
8. **Full-page extraction.** Tavily returns extracted text, not always the complete page.

---

## Notes on method

Three habits produced most of the findings here.

**Freeze inputs before comparing configurations.** Early comparisons ran the researcher separately per configuration, so different sources confounded every result. Fixtures made the ablation meaningful and made re-runs nearly free.

**Grade the instrument, not just the output.** Hand-grading found a guardrail that was wrong 4/4 times and a coverage bug that had voided a clean-looking result. It also found that the human annotator's own standard had drifted between sessions.

**Check whether a metric can move at all before interpreting its movement.** The selected-round improvement was bounded ≤ 0 by construction. A number that cannot go the other way is not evidence.

---

## License

<LICENSE>