"""Shared LLM factory — returns the right ChatOpenAI client based on model name."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.mada.config import settings


def get_llm(model: str | None = None, temperature: float | None = None) -> ChatOpenAI:
    """Return a ChatOpenAI instance configured for the active provider.

    Provider is inferred from the model name prefix:
      - ``deepseek-*``  → DeepSeek API (OpenAI-compatible, cheap SOTA)
      - everything else → OpenAI
    """
    m = model or settings.default_model
    t = temperature if temperature is not None else settings.temperature

    if m.startswith("deepseek-"):
        return ChatOpenAI(
            model=m,
            temperature=t,
            api_key=settings.deepseek_api_key or None,
            base_url=settings.deepseek_base_url,
        )

    return ChatOpenAI(
        model=m,
        temperature=t,
        api_key=settings.openai_api_key or None,
    )
