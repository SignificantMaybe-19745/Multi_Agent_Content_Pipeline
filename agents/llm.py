from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# Langfuse v3 moved CallbackHandler to langfuse.integrations.langchain
from langfuse.langchain import CallbackHandler


def get_langfuse_handler():
    # v3 reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST from env
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        require_env(name)
    return CallbackHandler()

def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}. Add it to .env.")
    return value


def get_llm(provider: str | None = None, temperature: float = 0.0):
    provider = (provider or os.getenv("PROVIDER", "gemini")).lower().strip()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or require_env("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=api_key,timeout=120, max_retries=1
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_MODEL", "gpt-oss-120b").strip()

        return ChatGroq(
            model=model,
            temperature=temperature,
            groq_api_key=require_env("GROQ_API_KEY"),timeout=120, max_retries=1
        )

    raise ValueError(f"Unsupported provider: {provider}. Use gemini or groq.")


def get_langfuse_handler():
    # v3 reads LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST from env
    require_env("LANGFUSE_PUBLIC_KEY")
    require_env("LANGFUSE_SECRET_KEY")
    return CallbackHandler()