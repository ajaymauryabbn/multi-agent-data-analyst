"""
Router agent — classifies user intent as sql_only | doc_only | hybrid.

Uses an LLM with structured JSON output parsed into a RouterOutput Pydantic model.
Falls back to "hybrid" if parsing fails (safest default — both agents run).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Literal

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.mada.config import settings
from src.mada.utils.prompts import ROUTER_PROMPT

logger = logging.getLogger(__name__)

IntentType = Literal["sql_only", "doc_only", "hybrid"]


# ── Output schema ─────────────────────────────────────────────────────────────

class RouterOutput(BaseModel):
    """Structured output from the router LLM call."""

    intent: IntentType = Field(
        description="Classified intent: sql_only, doc_only, or hybrid."
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why this intent was chosen.",
    )
    sql_needed: bool = Field(
        default=False,
        description="Whether a SQL agent should be invoked.",
    )
    doc_needed: bool = Field(
        default=False,
        description="Whether a document retrieval agent should be invoked.",
    )


# ── LLM factory ───────────────────────────────────────────────────────────────

def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.default_model,
        temperature=0.0,
        api_key=settings.openai_api_key or None,  # None lets the SDK read OPENAI_API_KEY env var
    )


# ── Chat history serialisation ────────────────────────────────────────────────

def _format_chat_history(messages: list[BaseMessage] | list[dict] | None) -> str:
    """Convert chat history to a compact string for the prompt."""
    if not messages:
        return "(no prior history)"

    lines: list[str] = []
    for msg in messages[-6:]:  # Keep last 3 turns (6 messages)
        if isinstance(msg, BaseMessage):
            role = msg.type.capitalize()
            content = msg.content
        elif isinstance(msg, dict):
            role = msg.get("role", "?").capitalize()
            content = msg.get("content", "")
        else:
            continue
        lines.append(f"{role}: {str(content)[:200]}")

    return "\n".join(lines) if lines else "(no prior history)"


# ── JSON extraction ───────────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]+?)\s*```", re.IGNORECASE)


def _extract_json(text: str) -> dict:
    """
    Try several strategies to extract a JSON object from LLM output.

    Raises json.JSONDecodeError if all strategies fail.
    """
    # 1. Look for a fenced code block first.
    m = _JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1))

    # 2. Try the whole string.
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # 3. Locate first '{' … last '}'.
    start = stripped.find("{")
    end = stripped.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(stripped[start:end])

    raise json.JSONDecodeError("No JSON object found", text, 0)


# ── Public API ────────────────────────────────────────────────────────────────

def classify_intent(
    query: str,
    chat_history: list[BaseMessage] | list[dict] | None = None,
) -> RouterOutput:
    """
    Classify the intent of *query* given optional *chat_history*.

    Always returns a valid RouterOutput — falls back to hybrid on any error.
    """
    history_str = _format_chat_history(chat_history)
    prompt = ROUTER_PROMPT.format(query=query, chat_history=history_str)

    try:
        llm = _get_llm()
        response = llm.invoke(prompt)
        raw = response.content if hasattr(response, "content") else str(response)
        logger.debug("Router raw response: %s", raw[:300])

        data = _extract_json(raw)
        output = RouterOutput(**data)
        logger.info(
            "Router classified '%s...' as '%s' (sql=%s, doc=%s)",
            query[:50],
            output.intent,
            output.sql_needed,
            output.doc_needed,
        )
        return output

    except Exception as exc:
        logger.warning(
            "Router failed (%s) — defaulting to 'hybrid'.",
            exc,
        )
        return RouterOutput(
            intent="hybrid",
            reasoning=f"Fallback due to router error: {exc}",
            sql_needed=True,
            doc_needed=True,
        )
