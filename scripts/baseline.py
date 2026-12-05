from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import get_client
from pydantic import BaseModel

from agents.llm import get_langfuse_handler, get_llm, invoke_llm_with_fallback


COST_PER_1M_TOKENS = {
    "default": {"input": 0.0, "output": 0.0}
}


class BaselineResult(BaseModel):
    topic: str
    platform: str
    provider: str
    model: str
    post: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_seconds: float
    estimated_cost_usd: float | None = None


def extract_usage(message: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(message, "usage_metadata", None)
    if usage is None:
        return None, None, None

    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    if not isinstance(usage, dict):
        try:
            usage = dict(usage)
        except Exception:
            return None, None, None

    prompt_tokens = usage.get("input_tokens") or usage.get("prompt_tokens")
    completion_tokens = usage.get("output_tokens") or usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    return prompt_tokens, completion_tokens, total_tokens


def estimate_cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if prompt_tokens is None or completion_tokens is None:
        return None
    pricing = COST_PER_1M_TOKENS.get(model, COST_PER_1M_TOKENS["default"])
    cost = (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000
    return round(cost, 6)


SYSTEM_PROMPT = """You are a senior ghostwriter.

Write an information-dense post.

Rules:
- No fluff.
- No invented statistics.
- No generic motivational filler.
- Use short paragraphs.
- Make it suitable for the requested platform.
- Write like a sharp human practitioner, not a marketing bot."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-prompt baseline content generator")
    parser.add_argument("topic", type=str)
    parser.add_argument("--platform", choices=["linkedin", "medium"], default="linkedin")
    parser.add_argument("--provider", choices=["gemini", "groq", "nvidia", "deepseek", "cheapllm"], default=None)
    parser.add_argument("--out", type=str, default="data/runs/baseline.jsonl")
    args = parser.parse_args()

    provider = (args.provider or os.getenv("PROVIDER", "gemini")).lower().strip()
    llm = get_llm(provider=provider, temperature=0.7)
    langfuse_handler = get_langfuse_handler()

    human_prompt = f"Topic: {args.topic}\nPlatform: {args.platform}\n\nWrite the post now."

    start = time.perf_counter()
    response, model_used = invoke_llm_with_fallback(
        messages=[SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human_prompt)],
        provider=provider,
        temperature=0.7,
        run_name=f"baseline.{args.platform}",
    )
    latency_seconds = time.perf_counter() - start

    # Extract post content safely
    if isinstance(response.content, str):
        post = response.content
    elif isinstance(response.content, list):
        post = "\n".join(str(chunk) for chunk in response.content)
    else:
        post = str(response.content)

    prompt_tokens, completion_tokens, total_tokens = extract_usage(response)
    model_name = model_used

    result = BaselineResult(
        topic=args.topic,
        platform=args.platform,
        provider=provider,
        model=model_name,
        post=post,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_seconds=round(latency_seconds, 3),
        estimated_cost_usd=estimate_cost(model_name, prompt_tokens, completion_tokens),
    )

    # Save to JSONL
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(result.model_dump_json() + "\n")

    print(result.model_dump_json(indent=2))
    print(f"\nSaved to {out_path}")

    # CRITICAL: Flush Langfuse so trace appears immediately
    get_client().flush()
    print("Langfuse trace flushed.")


if __name__ == "__main__":
    main()  