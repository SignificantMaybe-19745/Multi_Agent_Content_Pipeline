from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from agents.editor_diagnostics import EditorDiagnostics, analyze_draft
from agents.json_utils import extract_json
from agents.llm import invoke_llm_with_fallback, invoke_structured_with_fallback
from graph.state import EditorFeedback, EditorScores


class EditorScoresModel(BaseModel):
    clarity: int = 3
    density: int = 3
    structure: int = 3
    tone_fit: int = 3

    @field_validator("clarity", "density", "structure", "tone_fit", mode="before")
    @classmethod
    def clamp_scores(cls, value: Any) -> int:
        try:
            score = float(value)
        except Exception:
            return 3

        return max(1, min(5, round(score)))


class EditorFeedbackModel(BaseModel):
    scores: EditorScoresModel
    overall_score: float = 3.0
    must_fix: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)

    @field_validator("overall_score", mode="before")
    @classmethod
    def clamp_overall(cls, value: Any) -> float:
        try:
            score = float(value)
        except Exception:
            return 3.0

        return max(1.0, min(5.0, score))

    @field_validator("must_fix", "suggestions", mode="before")
    @classmethod
    def clean_list(cls, value: Any) -> list[str]:
        return _clean_feedback_list(value)


class EditorReview(BaseModel):
    topic: str
    platform: str
    feedback: EditorFeedback
    diagnostics: EditorDiagnostics
    llm_used: bool
    failure_reason: str | None = None


def _clean_feedback_list(value: Any, max_items: int = 8) -> list[str]:
    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    cleaned = []

    for item in value:
        if isinstance(item, dict):
            text = (
                item.get("issue")
                or item.get("text")
                or item.get("feedback")
                or str(item)
            )
        else:
            text = item

        text = str(text).strip()

        if not text:
            continue

        if text in cleaned:
            continue

        cleaned.append(text)

        if len(cleaned) >= max_items:
            break

    return cleaned


def _source_sort_key(source_id: str) -> int:
    if source_id.startswith("S") and source_id[1:].isdigit():
        return int(source_id[1:])
    return 10**9


def _to_editor_feedback(model: EditorFeedbackModel) -> EditorFeedback:
    scores = EditorScores(
        clarity=model.scores.clarity,
        density=model.scores.density,
        structure=model.scores.structure,
        tone_fit=model.scores.tone_fit,
    )

    return EditorFeedback(
        scores=scores,
        overall_score=round(model.overall_score, 2),
        must_fix=model.must_fix[:8],
        suggestions=model.suggestions[:8],
    )


def heuristic_feedback(
    platform: str,
    diagnostics: EditorDiagnostics,
) -> EditorFeedback:
    scores = {
        "clarity": 3,
        "density": 3,
        "structure": 3,
        "tone_fit": 3,
    }

    must_fix = []
    suggestions = []

    if diagnostics.word_count == 0:
        return EditorFeedback(
            scores=EditorScores(
                clarity=1,
                density=1,
                structure=1,
                tone_fit=1,
            ),
            overall_score=1.0,
            must_fix=["Draft is empty. Produce a complete draft."],
            suggestions=[],
        )

    if diagnostics.overlong_paragraph_count > 0:
        scores["clarity"] -= 1
        must_fix.append(
            f"Break up {diagnostics.overlong_paragraph_count} overlong paragraph(s) into shorter paragraphs."
        )

    if not diagnostics.has_hook:
        scores["structure"] -= 1
        must_fix.append("Rewrite the opening line into a sharper hook.")

    if not diagnostics.has_takeaway:
        suggestions.append("End with a concrete takeaway, recommendation, or question.")

    if diagnostics.uncited_factual_sentences > 0:
        scores["density"] -= 1
        must_fix.append(
            f"{diagnostics.uncited_factual_sentences} factual sentence(s) have no source "
            "citation. Add [S#] tags or remove those sentences."
        )

    if platform == "linkedin":
        if diagnostics.word_count > 350:
            scores["structure"] -= 1
            must_fix.append("Shorten the LinkedIn post to roughly 150-350 words.")

        if diagnostics.word_count < 120:
            scores["density"] -= 1
            must_fix.append(
                "Post is thin. Expand using facts already present in the provided sources."
            )

        if diagnostics.heading_count > 0:
            scores["tone_fit"] -= 1
            suggestions.append("Remove markdown headings for LinkedIn; use short paragraphs instead.")

    elif platform == "medium":
        if diagnostics.word_count < 700:
            scores["structure"] -= 1
            must_fix.append("Expand the Medium draft to at least 700-1200 words with sourced detail.")

        if diagnostics.heading_count < 2:
            scores["structure"] -= 1
            must_fix.append("Add clear section headings to structure the Medium article.")

        if diagnostics.bullet_count + diagnostics.table_line_count == 0:
            suggestions.append("Add at least one list, table, or structured comparison.")

    if diagnostics.fluff_phrase_count > 0:
        scores["tone_fit"] -= min(2, diagnostics.fluff_phrase_count)
        must_fix.append(
            f"Remove fluff phrases: {', '.join(diagnostics.fluff_phrases[:5])}."
        )

    clamped_scores = {
        key: max(1, min(5, value))
        for key, value in scores.items()
    }

    overall_score = round(sum(clamped_scores.values()) / 4, 2)

    if not must_fix:
        must_fix = [
            "No major quality blockers detected, but tighten citation discipline and prose."
        ]

    if not suggestions:
        suggestions = [
            "Remove any sentence that does not add a fact, example, or structural value."
        ]

    return EditorFeedback(
        scores=EditorScores(
            clarity=clamped_scores["clarity"],
            density=clamped_scores["density"],
            structure=clamped_scores["structure"],
            tone_fit=clamped_scores["tone_fit"],
        ),
        overall_score=overall_score,
        must_fix=must_fix[:8],
        suggestions=suggestions[:8],
    )


def run_editor(
    topic: str,
    platform: str,
    draft: str,
    valid_source_ids: set[str] | None = None,
    provider: str | None = None,
) -> EditorReview:
    platform = platform.lower().strip()

    diagnostics = analyze_draft(
        draft=draft,
        platform=platform,
    )

    if not draft.strip():
        feedback = heuristic_feedback(platform, diagnostics)

        return EditorReview(
            topic=topic,
            platform=platform,
            feedback=feedback,
            diagnostics=diagnostics,
            llm_used=False,
            failure_reason="Draft was empty.",
        )

    if platform == "linkedin":
        platform_expectations = """LinkedIn expectations:
- 150-350 words preferred.
- Strong first-line hook.
- Short paragraphs.
- No markdown headings.
- Concrete facts, examples, or mechanisms.
- Professional practitioner tone.
"""
    else:
        platform_expectations = """Medium expectations:
- 700-1800 words preferred.
- Clear section headings.
- Analytical structure.
- Concrete examples and mechanisms.
- Tables or lists where useful.
- Senior technical-writer tone.
"""

    valid_ids_text = (
        ", ".join(sorted(valid_source_ids, key=_source_sort_key))
        if valid_source_ids
        else "unknown"
    )

    diagnostics_json = diagnostics.model_dump_json(indent=2)

    system_prompt = """You are a strict senior content editor.

You evaluate quality only.

You do NOT judge factual truth.
You do NOT verify whether claims are correct.
You do NOT rewrite the whole draft.

You score:
- clarity
- density
- structure
- tone_fit

Each score is an integer from 1 to 5.

Rules:
- Be specific and actionable.
- Must_fix items should be high-impact quality blockers.
- Suggestions should be optional improvements.
- If factual statements lack source tags, flag that as citation discipline, not truthfulness.
- Do not request new examples, statistics or anecdotes. Only suggest changes achievable
  with the existing sources.
- Citations are mandatory infrastructure, not clutter. NEVER ask to remove, trim,
  consolidate or reduce [S#] citation tags. Every factual sentence must keep its
  citation. If the prose feels dense, suggest shortening sentences instead.
- Respect platform norms.
"""

    human_prompt = f"""Topic: {topic}
Platform: {platform}

{platform_expectations}

Valid source IDs available to the writer:
{valid_ids_text}

Diagnostics:
{diagnostics_json}

Draft:
{draft}

Return JSON in exactly this format:

{{
  "scores": {{
    "clarity": 4,
    "density": 3,
    "structure": 4,
    "tone_fit": 4
  }},
  "overall_score": 3.75,
  "must_fix": [
    "specific high-impact fix"
  ],
  "suggestions": [
    "optional improvement"
  ]
}}
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    try:
        model_feedback, _ = invoke_structured_with_fallback(
            schema=EditorFeedbackModel,
            messages=messages,
            provider=provider,
            temperature=0.0,
            run_name="editor.review",
        )

        feedback = _to_editor_feedback(model_feedback)

        return EditorReview(
            topic=topic,
            platform=platform,
            feedback=feedback,
            diagnostics=diagnostics,
            llm_used=True,
            failure_reason=None,
        )

    except Exception:
        try:
            response, _ = invoke_llm_with_fallback(
                messages=messages,
                provider=provider,
                temperature=0.0,
                run_name="editor.review.fallback",
            )

            data = extract_json(response.content)
            model_feedback = EditorFeedbackModel.model_validate(data)
            feedback = _to_editor_feedback(model_feedback)

            return EditorReview(
                topic=topic,
                platform=platform,
                feedback=feedback,
                diagnostics=diagnostics,
                llm_used=True,
                failure_reason=None,
            )

        except Exception as exc:
            feedback = heuristic_feedback(platform, diagnostics)

            return EditorReview(
                topic=topic,
                platform=platform,
                feedback=feedback,
                diagnostics=diagnostics,
                llm_used=False,
                failure_reason=f"LLM editor failed: {exc}",
            )