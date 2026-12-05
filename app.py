"""Replay demo for the Grounded Content Pipeline.

Reads exported JSON only. No API keys, no network calls, no live inference.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from ui import (
    CONFIG_LABELS,
    PALETTE,
    evidence_lens,
    results_view,
    shell_css,
)

DEMO_DIR = Path("data/demo")
SUMMARY_PATH = Path("data/eval/summary.json")
JUDGE_GLOB = "data/eval/judged_*.jsonl"

st.set_page_config(
    page_title="Grounded Content Pipeline · Evidence Lens",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(shell_css(), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_payloads() -> list[dict[str, Any]]:
    out = []
    for path in sorted(DEMO_DIR.glob("*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


@st.cache_data(show_spinner=False)
def load_summary() -> dict[str, Any] | None:
    if not SUMMARY_PATH.exists():
        return None
    try:
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_judges() -> dict[str, Any]:
    tally: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    for path in sorted(Path(".").glob(JUDGE_GLOB)):
        name = path.stem.replace("judged_", "")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        counts: dict[str, dict[str, int]] = defaultdict(lambda: {"wins": 0, "n": 0})
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            left, right = row.get("left"), row.get("right")
            if not left or not right:
                continue
            key = f"{left} vs {right}"
            counts[key]["n"] += 1
            if row.get("winner_config") == right:
                counts[key]["wins"] += 1
        for key, val in counts.items():
            tally[key][name] = dict(val)
    return dict(tally)


def build_study(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    summary = load_summary()
    if summary:
        configs = {k: v for k, v in summary.items() if isinstance(v, dict)}
        source = "full study · frozen fixtures · held-out topics"
    else:
        acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for payload in payloads:
            for cfg, entry in payload.get("configs", {}).items():
                rate = entry.get("corpus_unsupported_rate")
                if rate is not None:
                    acc[cfg]["corpus"].append(rate)
                tokens = (entry.get("metrics") or {}).get("total_tokens")
                if tokens:
                    acc[cfg]["tokens"].append(tokens)
                internal = entry.get("internal_unsupported_rate")
                if internal is not None:
                    acc[cfg]["internal"].append(internal)
        configs = {}
        for cfg, buckets in acc.items():
            rates = buckets["corpus"]
            if not rates:
                continue
            ordered = sorted(rates)
            mid = len(ordered) // 2
            median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            configs[cfg] = {
                "n": len(rates),
                "corpus_mean": sum(rates) / len(rates),
                "corpus_median": median,
                "internal_mean": (sum(buckets["internal"]) / len(buckets["internal"])) if buckets["internal"] else None,
                "tokens_mean": (sum(buckets["tokens"]) / len(buckets["tokens"])) if buckets["tokens"] else None,
                "rounds_mean": None,
            }
        source = f"exported demo payloads · {len(payloads)} topic(s)"
    return {"configs": configs, "judges": load_judges(), "source": source}


def masthead() -> None:
    st.markdown(
        """
        <div class="masthead">
          <div class="eyebrow"></div>
          <h1>Every sentence, checked against its sources.</h1>
          <p>A multi-agent pipeline writes technical articles from retrieved web evidence, then verifies
          each sentence against the passages it cites. This is a replay of real runs — click any sentence
          to see the evidence the verifier was given and the quote it returned.</p>
          <div class="warnstrip">
            <b>Read the metric correctly.</b>
            <span>Highlighted red means <em>not verifiable from the ten retrieved sources</em>, not
            <em>false</em>. The baseline never saw the corpus, so its parametric claims are penalised by
            construction. This measures verifiability, not truth.</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar(payloads: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    p = PALETTE
    with st.sidebar:
        st.markdown(
            f"""
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.06rem;font-weight:700;
                        letter-spacing:-.01em;margin-bottom:3px;color:{p['text']}">Evidence Lens</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:.64rem;letter-spacing:.18em;
                        color:{p['dim']};text-transform:uppercase;margin-bottom:18px">
              grounded content pipeline
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not payloads:
            return None, "F"

        topics = [d["topic"] for d in payloads]
        chosen = st.selectbox("Topic", topics, index=0, key="topic")
        payload = next(d for d in payloads if d["topic"] == chosen)

        grounded = sorted(c for c in payload.get("configs", {}) if c != "A")
        default = "F" if "F" in grounded else (grounded[0] if grounded else "F")
        config = st.selectbox(
            "Grounded configuration",
            grounded or ["F"],
            index=(grounded.index(default) if default in grounded else 0),
            format_func=lambda c: f"{c} · {CONFIG_LABELS.get(c, '')}",
            key="config",
        )

        st.markdown(
            f"""
            <div class="sidecard">
              <h4>Verdict legend</h4>
              <div class="legrow"><i class="legdot" style="background:{p['supported']};color:{p['supported']}"></i>
                <b>Supported</b><span>— evidence backs it</span></div>
              <div class="legrow"><i class="legdot" style="background:{p['unsupported']};color:{p['unsupported']}"></i>
                <b>Unsupported</b><span>— detail missing</span></div>
              <div class="legrow"><i class="legdot" style="background:{p['contradicted']};color:{p['contradicted']}"></i>
                <b>Contradicted</b><span>— source says opposite</span></div>
              <div class="legrow"><i class="legdot" style="background:{p['unchecked']};color:{p['unchecked']}"></i>
                <b>Unchecked</b><span>— heading or fragment</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        entry = payload["configs"].get(config, {})
        metrics = entry.get("metrics") or {}
        rounds = entry.get("rounds") or []
        selected = entry.get("selected_round")
        st.markdown(
            f"""
            <div class="sidecard">
              <h4>This run</h4>
              <div class="statline"><span>Corpus unsupported</span><b>{_pct(entry.get('corpus_unsupported_rate'))}</b></div>
              <div class="statline"><span>Internal unsupported</span><b>{_pct(entry.get('internal_unsupported_rate'))}</b></div>
              <div class="statline"><span>Rounds run</span><b>{len(rounds) or '—'}</b></div>
              <div class="statline"><span>Round shipped</span><b>{selected if selected else '—'}</b></div>
              <div class="statline"><span>Total tokens</span><b>{_int(metrics.get('total_tokens'))}</b></div>
              <div class="statline"><span>Quote flags</span><b>{entry.get('quote_failures') if entry.get('quote_failures') is not None else '—'}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("How to read this"):
            st.markdown(
                """
                - **Click a sentence** to open the evidence drawer.
                - **Filter chips** isolate one verdict class.
                - **Round chips** show what best-round selection rejected.
                - **Sync scroll** keeps both drafts aligned.
                - Earlier rounds show raw text; verdicts exist for the shipped round only.
                """
            )

        return payload, config


def _pct(v: Any) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def _int(v: Any) -> str:
    return "—" if v is None else f"{int(v):,}"


def empty_state() -> None:
    st.markdown(
        """
        <div class="empty">
          <h3>No demo payloads found</h3>
          <p>Export a few real runs, then reload this page. The app reads only the exported JSON.</p>
          <code>python -m scripts.export_demo --topics-file data/topics_grid.txt --limit 3</code>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    masthead()
    payloads = load_payloads()
    payload, config = sidebar(payloads)

    if not payloads or payload is None:
        empty_state()
        return

    tab_lens, tab_results = st.tabs(["◆  Evidence Lens", "▲  Study Results"])

    with tab_lens:
        components.html(evidence_lens(payload, config), height=940, scrolling=False)

    with tab_results:
        study = build_study(payloads)
        components.html(results_view(study), height=1750, scrolling=False)


main()