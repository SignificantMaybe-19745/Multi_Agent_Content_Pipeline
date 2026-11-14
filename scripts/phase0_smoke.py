from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import get_langfuse_handler, get_llm
from graph.state import PipelineState
from langfuse import get_client


class SmokeOutput(BaseModel):
    title: str = Field(..., min_length=5, max_length=120)
    summary: str = Field(..., min_length=20, max_length=400)
    keywords: list[str] = Field(default_factory=list, max_length=5)
    target_platform: Literal["linkedin", "medium"] = "linkedin"


def main() -> None:
    state = PipelineState(topic="Why AI systems need evaluation loops")

    llm = get_llm()
    structured_llm = llm.with_structured_output(SmokeOutput)
    langfuse_handler = get_langfuse_handler()

    messages = [
        SystemMessage(
            content=(
                "You are a concise technical content strategist. "
                "Return only valid JSON."
            )
        ),
        HumanMessage(
            content=(
                f"Create a small content plan for: {state.topic}"
            )
        ),
    ]

    result = structured_llm.invoke(
        messages,
        config={"callbacks": [langfuse_handler]},
    )

    print("Initial state:")
    print(state.model_dump_json(indent=2))

    print("\nStructured LLM output:")
    print(result.model_dump_json(indent=2))
    get_client().flush()
    print("\nPhase 0 smoke test complete. Check Langfuse for the trace.")


if __name__ == "__main__":
    main()
