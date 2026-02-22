"""LangChain callback handler for agent observability and tracing."""

import time
from typing import Any, Union
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.mada.utils.logging_config import get_logger

logger = get_logger(__name__)


class AgentTraceCallback(BaseCallbackHandler):
    """
    Lightweight callback that captures key events during a graph run.

    Usage
    -----
    cb = AgentTraceCallback()
    chain.invoke(input, config={"callbacks": [cb]})
    print(cb.trace)     # list of event dicts
    print(cb.summary()) # human-readable log
    """

    def __init__(self) -> None:
        super().__init__()
        self.trace: list[dict] = []
        self._llm_start_times: dict[str, float] = {}

    # ── LLM events ───────────────────────────────────────────────────────────

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        key = str(run_id)
        self._llm_start_times[key] = time.perf_counter()
        event = {
            "event": "llm_start",
            "model": serialized.get("kwargs", {}).get("model_name")
            or serialized.get("name", "unknown"),
            "prompt_chars": sum(len(p) for p in prompts),
        }
        self.trace.append(event)
        logger.debug("LLM start", extra=event)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        key = str(run_id)
        elapsed = time.perf_counter() - self._llm_start_times.pop(key, time.perf_counter())
        # Token usage may or may not be present depending on the provider.
        usage = {}
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {})
        event = {
            "event": "llm_end",
            "latency_s": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
        self.trace.append(event)
        logger.debug("LLM end", extra=event)

    def on_llm_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        event = {"event": "llm_error", "error": str(error)}
        self.trace.append(event)
        logger.warning("LLM error", extra=event)

    # ── Tool events ───────────────────────────────────────────────────────────

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        event = {
            "event": "tool_start",
            "tool": serialized.get("name", "unknown"),
            "input_preview": input_str[:120],
        }
        self.trace.append(event)
        logger.debug("Tool start", extra=event)

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        event = {
            "event": "tool_end",
            "output_chars": len(output),
        }
        self.trace.append(event)
        logger.debug("Tool end", extra=event)

    def on_tool_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        event = {"event": "tool_error", "error": str(error)}
        self.trace.append(event)
        logger.warning("Tool error", extra=event)

    # ── Chain events ──────────────────────────────────────────────────────────

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        event = {
            "event": "chain_start",
            "chain": serialized.get("name", "unknown"),
        }
        self.trace.append(event)

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self.trace.append({"event": "chain_end"})

    # ── Helpers ───────────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a concise human-readable trace summary."""
        lines = []
        for i, ev in enumerate(self.trace, 1):
            name = ev.get("event", "?")
            detail = ""
            if name == "llm_start":
                detail = f"model={ev.get('model')} chars={ev.get('prompt_chars')}"
            elif name == "llm_end":
                detail = f"latency={ev.get('latency_s')}s tokens={ev.get('completion_tokens')}"
            elif name == "tool_start":
                detail = f"tool={ev.get('tool')} input={ev.get('input_preview', '')!r}"
            elif name in ("llm_error", "tool_error"):
                detail = f"error={ev.get('error')}"
            lines.append(f"  {i:02d}. {name:<16} {detail}")
        return "\n".join(lines) if lines else "(empty trace)"

    def reset(self) -> None:
        """Clear trace for reuse across multiple invocations."""
        self.trace.clear()
        self._llm_start_times.clear()
