from __future__ import annotations

import os
import time
from typing import Any, List, Tuple

from dotenv import load_dotenv

load_dotenv()

from langfuse.langchain import CallbackHandler
from langchain_nvidia_ai_endpoints import ChatNVIDIA

def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}. Add it to .env.")
    return value


def get_langfuse_handler():
    # Langfuse v3 reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST from env.
    require_env("LANGFUSE_PUBLIC_KEY")
    require_env("LANGFUSE_SECRET_KEY")
    return CallbackHandler()


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    result = []

    for item in items:
        item = item.strip()
        if not item:
            continue

        if item not in seen:
            seen.add(item)
            result.append(item)

    return result


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default

    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default

    try:
        return float(raw)
    except ValueError:
        return default


def get_provider(provider: str | None = None) -> str:
    return (provider or os.getenv("PROVIDER", "groq")).lower().strip()


def get_groq_models() -> List[str]:
    """
    Returns the Groq model fallback chain.

    Priority:
    1. GROQ_MODELS comma-separated list
    2. GROQ_MODEL primary model + default Groq fallback models
    """
    raw_models = os.getenv("GROQ_MODELS", "").strip()

    if raw_models:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
    else:
        models = []

        primary = os.getenv("GROQ_MODEL", "").strip()
        if primary:
            models.append(primary)

        default_models = [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
        ]

        models.extend(default_models)

    models = _dedupe_preserve_order(models)

    if not models:
        raise RuntimeError("No Groq models configured. Set GROQ_MODELS or GROQ_MODEL in .env.")

    return models


def get_gemini_models() -> List[str]:
    """
    Optional Gemini fallback chain.

    For now Gemini is not the main dev path, but this keeps the code symmetric.
    """
    raw_models = os.getenv("GEMINI_MODELS", "").strip()

    if raw_models:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
    else:
        models = []

        primary = os.getenv("GEMINI_MODEL", "").strip()
        if primary:
            models.append(primary)
        else:
            models.append("gemini-1.5-flash")

    models = _dedupe_preserve_order(models)

    if not models:
        raise RuntimeError("No Gemini models configured. Set GEMINI_MODELS or GEMINI_MODEL in .env.")

    return models


def get_llm_candidates(
    provider: str | None = None,
    temperature: float = 0.0,
):
    """
    Returns a list of LangChain chat models to try in order.

    For Groq, this returns all models in the fallback chain.
    For Gemini, this usually returns one model unless GEMINI_MODELS is set.
    """
    provider = get_provider(provider)

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = require_env("GROQ_API_KEY")
        models = get_groq_models()

        return [
            ChatGroq(
                model=model,
                temperature=temperature,
                groq_api_key=api_key,
            )
            for model in models
        ]

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or require_env("GEMINI_API_KEY")
        models = get_gemini_models()

        return [
            ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                google_api_key=api_key,
            )
            for model in models
        ]


    if provider == "nvidia":
        api_key = require_env("NVIDIA_API_KEY")
        raw_models = os.getenv("NVIDIA_MODELS", "").strip()
    if raw_models:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
    else:
        models = [
            "mistralai/mistral-large-4-1t-a52b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "deepseek-ai/deepseek-v4.1-flash"
        ]

    return [
        ChatNVIDIA(
            model=model,
            api_key=api_key,
            temperature=temperature,
        )
        for model in models
    ]

    raise ValueError(f"Unsupported provider: {provider}. Use groq or gemini.")


def get_llm(
    provider: str | None = None,
    temperature: float = 0.0,
):
    """
    Backward-compatible helper.

    Returns only the first model candidate.
    New code should prefer invoke_llm_with_fallback().
    """
    candidates = get_llm_candidates(provider=provider, temperature=temperature)
    return candidates[0]


def _model_name(llm: Any) -> str:
    return str(
        getattr(llm, "model", None)
        or getattr(llm, "model_name", "unknown")
    )


def _safe_run_name(run_name: str | None, model_name: str, attempt: int) -> str | None:
    if not run_name:
        return None

    safe_model = model_name.replace("/", "-").replace(":", "-").replace(".", "-")
    return f"{run_name}.{safe_model}.attempt-{attempt}"


def _make_config(handler: CallbackHandler, run_name: str | None) -> dict:
    config = {
        "callbacks": [handler],
    }

    if run_name:
        config["run_name"] = run_name

    return config


def invoke_llm_with_fallback(
    messages: List[Any],
    provider: str | None = None,
    temperature: float = 0.0,
    run_name: str | None = None,
) -> Tuple[Any, str]:
    """
    Invokes a chat model with fallback across multiple models.

    Returns:
        response, model_name
    """
    candidates = get_llm_candidates(provider=provider, temperature=temperature)
    handler = get_langfuse_handler()

    attempts_per_model = max(1, _int_env("LLM_ATTEMPTS_PER_MODEL", 1))
    retry_sleep_seconds = _float_env("LLM_RETRY_SLEEP_SECONDS", 2.0)

    errors = []

    for llm in candidates:
        model_name = _model_name(llm)

        for attempt in range(1, attempts_per_model + 1):
            current_run_name = _safe_run_name(run_name, model_name, attempt)

            try:
                config = _make_config(handler, current_run_name)
                response = llm.invoke(messages, config=config)
                return response, model_name

            except Exception as exc:
                errors.append(f"{model_name} attempt {attempt}: {exc}")

                if attempt < attempts_per_model:
                    time.sleep(retry_sleep_seconds)

                continue

    raise RuntimeError(
        "All LLM candidates failed.\n\n" + "\n\n".join(errors)
    )


def invoke_structured_with_fallback(
    schema: Any,
    messages: List[Any],
    provider: str | None = None,
    temperature: float = 0.0,
    run_name: str | None = None,
) -> Tuple[Any, str]:
    """
    Invokes structured output with fallback across multiple models.

    Returns:
        validated_output, model_name
    """
    candidates = get_llm_candidates(provider=provider, temperature=temperature)
    handler = get_langfuse_handler()

    attempts_per_model = max(1, _int_env("LLM_ATTEMPTS_PER_MODEL", 1))
    retry_sleep_seconds = _float_env("LLM_RETRY_SLEEP_SECONDS", 2.0)

    errors = []

    for llm in candidates:
        model_name = _model_name(llm)

        for attempt in range(1, attempts_per_model + 1):
            current_run_name = _safe_run_name(run_name, model_name, attempt)

            try:
                structured_llm = llm.with_structured_output(schema)
                config = _make_config(handler, current_run_name)

                result = structured_llm.invoke(messages, config=config)

                if result is None:
                    raise ValueError("Structured output returned None.")

                if not isinstance(result, schema):
                    result = schema.model_validate(result)

                return result, model_name

            except Exception as exc:
                errors.append(f"{model_name} attempt {attempt}: {exc}")

                if attempt < attempts_per_model:
                    time.sleep(retry_sleep_seconds)

                continue

    raise RuntimeError(
        "All structured-output LLM candidates failed.\n\n" + "\n\n".join(errors)
    )