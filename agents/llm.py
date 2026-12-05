from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from typing import Any, Final, List, Tuple
from graph.config import MAX_PROMPT_CHARS

from dotenv import load_dotenv

load_dotenv()

from langfuse.langchain import CallbackHandler

logger = logging.getLogger(__name__)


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


# --------------------------------------------------------------------------- #
# Rate limiting: request pacing + sliding-window token budget
# --------------------------------------------------------------------------- #

_RATE_LOCK = threading.Lock()
_LAST_CALL_AT: list[float] = []
_TOKEN_WINDOW: list[tuple[float, int]] = []

TPM_WINDOW_SECONDS: Final[float] = 60.0
CHARS_PER_TOKEN: Final[int] = 4
PER_MESSAGE_OVERHEAD: Final[int] = 32
BASE_PROMPT_OVERHEAD: Final[int] = 512


def _pace_requests() -> None:
    """Block until MIN_REQUEST_INTERVAL_SECONDS has passed since the last call.

    Process-wide and thread-safe, so parallel graph branches pace together.
    """
    interval = _float_env("MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    if interval <= 0:
        return

    while True:
        with _RATE_LOCK:
            now = time.monotonic()
            last = _LAST_CALL_AT[0] if _LAST_CALL_AT else None
            if last is None or now - last >= interval:
                _LAST_CALL_AT[:] = [now]
                return
            wait = interval - (now - last)
        time.sleep(max(wait, 0.05))


def _is_rate_limit(exc: Exception) -> bool:
    """True for 429 / quota / rate-limit errors (as opposed to timeouts)."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("429", "rate limit", "rate_limit", "too many requests", "quota")
    )


def _estimate_prompt_tokens(messages: List[Any]) -> int:
    """Rough prompt size: ~4 chars/token plus per-message overhead."""
    chars = sum(len(str(getattr(m, "content", m))) for m in messages)
    return int(chars / CHARS_PER_TOKEN) + PER_MESSAGE_OVERHEAD * len(messages) + BASE_PROMPT_OVERHEAD

def _prompt_chars(messages: List[Any]) -> int:
    """Total character count of a message list."""
    return sum(len(str(getattr(message, "content", message))) for message in messages)


def _log_prompt_size(messages: List[Any], run_name: str | None) -> None:
    """Log prompt size and warn when it exceeds the configured limit.

    Enforcement is by the evidence budgets; this is the detector that proves
    no call silently breaches the provider's token window.
    """
    chars = _prompt_chars(messages)
    limit = _int_env("MAX_PROMPT_CHARS", MAX_PROMPT_CHARS)
    label = run_name or "unnamed"

    if chars > limit:
        logger.warning("prompt %s: %d chars EXCEEDS limit %d", label, chars, limit)
    else:
        logger.info("prompt %s: %d chars (limit %d)", label, chars, limit)


def _retry_after_seconds(exc: Exception) -> float | None:
    """Parse 'Please try again in 37.76s' from a provider rate-limit error."""
    match = re.search(r"try again in ([\d.]+)\s*s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return None


def _wait_for_token_budget(provider: str, estimated_tokens: int) -> None:
    """Block until the sliding 60s token window has room for this request.

    Groq free tier limits TOKENS per minute, not requests. Request spacing alone
    cannot prevent a 429 when one prompt is most of the minute's budget.
    """
    if provider != "groq":
        return

    limit = _int_env("GROQ_TPM_LIMIT", 8000)
    usable = int(limit * _float_env("TPM_SAFETY_RATIO", 0.8))

    if estimated_tokens >= usable:
        logger.warning(
            "Estimated %d tokens exceeds usable TPM budget %d; request may 429. "
            "Shrink the prompt.",
            estimated_tokens,
            usable,
        )
        return

    while True:
        with _RATE_LOCK:
            now = time.monotonic()
            _TOKEN_WINDOW[:] = [
                (t, n) for t, n in _TOKEN_WINDOW if now - t < TPM_WINDOW_SECONDS
            ]
            used = sum(n for _, n in _TOKEN_WINDOW)
            if used + estimated_tokens <= usable:
                return
            oldest = min(t for t, _ in _TOKEN_WINDOW)
            wait = TPM_WINDOW_SECONDS - (now - oldest) + 0.5

        logger.info(
            "TPM budget %d/%d used, need %d; waiting %.1fs",
            used,
            usable,
            estimated_tokens,
            wait,
        )
        time.sleep(max(wait, 0.5))


def _record_tokens(provider: str, tokens: int) -> None:
    """Record actual token usage in the sliding window."""
    if provider != "groq" or tokens <= 0:
        return
    with _RATE_LOCK:
        _TOKEN_WINDOW.append((time.monotonic(), tokens))


def _actual_tokens(result: Any) -> int | None:
    usage = getattr(result, "usage_metadata", None)
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if total:
            return int(total)
    return None


# --------------------------------------------------------------------------- #
# Model chains
# --------------------------------------------------------------------------- #


def get_groq_models() -> List[str]:
    """Returns the Groq model fallback chain.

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

        models.extend(
            [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
            ]
        )

    models = _dedupe_preserve_order(models)

    if not models:
        raise RuntimeError("No Groq models configured. Set GROQ_MODELS or GROQ_MODEL in .env.")

    return models


def get_gemini_models() -> List[str]:
    """Optional Gemini fallback chain."""
    raw_models = os.getenv("GEMINI_MODELS", "").strip()

    if raw_models:
        models = [m.strip() for m in raw_models.split(",") if m.strip()]
    else:
        models = []

        primary = os.getenv("GEMINI_MODEL", "").strip()
        models.append(primary if primary else "gemini-1.5-flash")

    models = _dedupe_preserve_order(models)

    if not models:
        raise RuntimeError("No Gemini models configured. Set GEMINI_MODELS or GEMINI_MODEL in .env.")

    return models


def _models_from_env(env_var: str, default: list[str]) -> list[str]:
    """Read a comma-separated model list from env, or use the default."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return default
    return _dedupe_preserve_order([m.strip() for m in raw.split(",") if m.strip()])


def _force_no_sdk_retries(llm: Any) -> None:
    """Zero out retries on the inner SDK client when the wrapper ignores max_retries."""
    for attr in ("client", "_client", "async_client", "root_client", "root_async_client"):
        inner = getattr(llm, attr, None)
        if inner is not None and hasattr(inner, "max_retries"):
            try:
                inner.max_retries = 0
            except Exception:
                pass


def get_llm_candidates(
    provider: str | None = None,
    temperature: float = 0.0,
):
    """Return a list of LangChain chat models to try in order.

    SDK-level retries are disabled everywhere: rate limiting is handled by
    _pace_requests(), _wait_for_token_budget() and _execute_with_fallback().
    """
    provider = get_provider(provider)
    timeout = _float_env("LLM_TIMEOUT_SECONDS", 120.0)

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = require_env("GROQ_API_KEY")
        models = _models_from_env("GROQ_MODELS", get_groq_models())

        clients = []
        for model in models:
            llm = ChatGroq(
                model=model,
                temperature=temperature,
                groq_api_key=api_key,
                max_retries=0,
                timeout=timeout,
                max_tokens=_int_env("LLM_MAX_OUTPUT_TOKENS", 4096),
            )
            _force_no_sdk_retries(llm)
            clients.append(llm)
        return clients

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or require_env("GEMINI_API_KEY")
        models = _models_from_env("GEMINI_MODELS", get_gemini_models())

        clients = []
        for model in models:
            llm = ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                google_api_key=api_key,
                max_retries=0,
                timeout=timeout,
            )
            _force_no_sdk_retries(llm)
            clients.append(llm)
        return clients

    if provider == "nvidia":
        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        api_key = require_env("NVIDIA_API_KEY")
        models = _models_from_env(
            "NVIDIA_MODELS",
            [
                "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
                "nvidia/nemotron-3-ultra-550b-a55b",

            ],
        )

        # Thinking is OFF by default: it makes calls slower and can consume the
        # whole output budget before any answer text is produced.
        thinking = os.getenv("NVIDIA_ENABLE_THINKING", "0").strip() == "1"
        model_kwargs: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": thinking}
        }
        if thinking:
            model_kwargs["reasoning_budget"] = _int_env("NVIDIA_REASONING_BUDGET", 4096)

        clients = []
        for model in models:
            llm = ChatNVIDIA(
                model=model,
                api_key=api_key,
                temperature=temperature,
                timeout=timeout,
                max_tokens=_int_env("LLM_MAX_OUTPUT_TOKENS", 4096),
                model_kwargs=model_kwargs,
            )
            _force_no_sdk_retries(llm)
            clients.append(llm)
        return clients

    if provider == "cheapllm":
        from langchain_openai import ChatOpenAI

        api_key = require_env("CHEAPLLM_API_KEY")
        base_url = os.getenv("CHEAPLLM_BASE_URL", "https://cheapllm.shop/v1").strip()
        models = _models_from_env("CHEAPLLM_MODELS", ["deepseek-v4.1-flash-1017"])

        clients = []
        for model in models:
            llm = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_retries=0,
                timeout=timeout,
            )
            _force_no_sdk_retries(llm)
            clients.append(llm)
        return clients

    if provider == "deepseek":
        from langchain_openai import ChatOpenAI

        api_key = require_env("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip()
        models = _models_from_env(
            "DEEPSEEK_MODELS",
            ["deepseek-chat", "deepseek-reasoner"],
        )

        clients = []
        for model in models:
            llm = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_retries=0,
                timeout=timeout,
            )
            _force_no_sdk_retries(llm)
            clients.append(llm)
        return clients

    raise ValueError(
        f"Unsupported provider: {provider}. "
        "Use groq, gemini, nvidia, cheapllm or deepseek."
    )


def get_llm(
    provider: str | None = None,
    temperature: float = 0.0,
):
    """Backward-compatible helper returning only the first candidate.

    New code should prefer invoke_llm_with_fallback(), which adds pacing,
    token budgeting, rate-limit waiting and model fallback.
    """
    candidates = get_llm_candidates(provider=provider, temperature=temperature)
    return candidates[0]


def _model_name(llm: Any) -> str:
    return str(getattr(llm, "model", None) or getattr(llm, "model_name", "unknown"))


def _safe_run_name(run_name: str | None, model_name: str, attempt: int) -> str | None:
    if not run_name:
        return None

    safe_model = model_name.replace("/", "-").replace(":", "-").replace(".", "-")
    return f"{run_name}.{safe_model}.attempt-{attempt}"


def _make_config(handler: CallbackHandler, run_name: str | None) -> dict:
    config = {"callbacks": [handler]}

    if run_name:
        config["run_name"] = run_name

    return config


# --------------------------------------------------------------------------- #
# Resilient invocation
# --------------------------------------------------------------------------- #


def _execute_with_fallback(
    messages: List[Any],
    provider: str | None,
    temperature: float,
    run_name: str | None,
    schema: Any | None = None,
) -> Tuple[Any, str]:
    """Invoke with pacing, TPM budgeting, rate-limit waiting and model fallback.

    A rate limit retries the SAME model after waiting out the window, because
    every model in the chain shares one organization-level quota. Only genuine
    failures (or exhausted rate-limit retries) advance to the next model.
    """
    candidates = get_llm_candidates(provider=provider, temperature=temperature)
    handler = get_langfuse_handler()
    resolved = get_provider(provider)
    estimated = _estimate_prompt_tokens(messages)
    _log_prompt_size(messages, run_name)

    max_rate_retries = _int_env("RATE_LIMIT_MAX_RETRIES", 8)
    attempts_per_model = max(1, _int_env("LLM_ATTEMPTS_PER_MODEL", 2))
    errors: List[str] = []

    for llm in candidates:
        model_name = _model_name(llm)
        rate_retries = 0
        other_attempts = 0

        while True:
            _pace_requests()
            _wait_for_token_budget(resolved, estimated)

            attempt_label = rate_retries + other_attempts + 1
            config = _make_config(
                handler, _safe_run_name(run_name, model_name, attempt_label)
            )

            try:
                if schema is None:
                    result = llm.invoke(messages, config=config)
                else:
                    result = llm.with_structured_output(schema).invoke(
                        messages, config=config
                    )
                    if result is None:
                        raise ValueError("Structured output returned None.")
                    if not isinstance(result, schema):
                        result = schema.model_validate(result)

                _record_tokens(resolved, _actual_tokens(result) or estimated)
                return result, model_name

            except Exception as exc:
                errors.append(f"{model_name} attempt {attempt_label}: {exc}")

                if _is_rate_limit(exc):
                    rate_retries += 1
                    if rate_retries <= max_rate_retries:
                        wait = _retry_after_seconds(exc) or _float_env(
                            "RATE_LIMIT_COOLDOWN_SECONDS", 60.0
                        )
                        wait += random.uniform(
                            0.0, _float_env("RETRY_JITTER_SECONDS", 3.0)
                        )
                        logger.warning(
                            "%s rate limited (%d/%d); waiting %.1fs then retrying same model",
                            model_name,
                            rate_retries,
                            max_rate_retries,
                            wait,
                        )
                        time.sleep(wait)
                        continue

                    logger.warning(
                        "%s exhausted rate-limit retries; trying next model", model_name
                    )
                    break

                other_attempts += 1
                if other_attempts < attempts_per_model:
                    time.sleep(_float_env("LLM_RETRY_SLEEP_SECONDS", 5.0))
                    continue
                break

    label = "structured-output " if schema is not None else ""
    raise RuntimeError(
        f"All {label}LLM candidates failed.\n\n" + "\n\n".join(errors)
    )


def invoke_llm_with_fallback(
    messages: List[Any],
    provider: str | None = None,
    temperature: float = 0.0,
    run_name: str | None = None,
) -> Tuple[Any, str]:
    """Invoke a chat model with full resilience. Returns (response, model_name)."""
    return _execute_with_fallback(messages, provider, temperature, run_name, schema=None)


def invoke_structured_with_fallback(
    schema: Any,
    messages: List[Any],
    provider: str | None = None,
    temperature: float = 0.0,
    run_name: str | None = None,
) -> Tuple[Any, str]:
    """Invoke structured output with full resilience. Returns (output, model_name)."""
    return _execute_with_fallback(messages, provider, temperature, run_name, schema=schema)