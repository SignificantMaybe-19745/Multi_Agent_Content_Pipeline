from __future__ import annotations

import json
import re
from typing import Any


def strip_code_fences(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def extract_json(text: str) -> Any:
    """
    Extract JSON from LLM output.

    Handles:
    - raw JSON
    - JSON wrapped in code fences
    - trailing commas
    - JSON embedded in surrounding prose
    """
    cleaned = strip_code_fences(text)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    cleaned_no_trailing = _remove_trailing_commas(cleaned)

    try:
        return json.loads(cleaned_no_trailing)
    except json.JSONDecodeError:
        pass

    object_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    array_match = re.search(r"\[.*\]", cleaned, re.DOTALL)

    for match in (object_match, array_match):
        if not match:
            continue

        candidate = match.group(0)

        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        try:
            return json.loads(_remove_trailing_commas(candidate))
        except json.JSONDecodeError:
            pass

    raise ValueError("Could not extract JSON from LLM output.")