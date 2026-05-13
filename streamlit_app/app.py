"""MADA — Streamlit chat interface.

Run from the project root:

    streamlit run streamlit_app/app.py --server.port 8501

Or via Makefile:

    make run-ui

Features
--------
- Persistent multi-turn chat via session state
- Routing decision badge (sql_only / doc_only / hybrid)
- Expandable SQL query + results panel
- Expandable retrieved document chunks panel
- Expandable agent trace (step-by-step decision log)
- Sidebar: model selector, temperature, clear-history
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="MADA — Multi-Agent Data Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Helpers ────────────────────────────────────────────────────────────────────

INTENT_BADGE: dict[str, str] = {
    "sql_only": "🗃️ SQL Only",
    "doc_only": "📄 Doc Only",
    "hybrid":   "🔀 Hybrid",
    "unknown":  "❓ Unknown",
}

INTENT_COLOR: dict[str, str] = {
    "sql_only": "#1f77b4",
    "doc_only": "#2ca02c",
    "hybrid":   "#ff7f0e",
    "unknown":  "#7f7f7f",
}


def _badge(intent: str) -> str:
    label = INTENT_BADGE.get(intent, intent)
    color = INTENT_COLOR.get(intent, "#999")
    return (
        f'<span style="background:{color};color:#fff;padding:2px 10px;'
        f'border-radius:12px;font-size:0.8em;font-weight:600;">{label}</span>'
    )


# ── Session state initialisation ───────────────────────────────────────────────

def _init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        # Each entry: {role, content, meta}
        # meta holds intent, sql, sql_result, doc_result, sources, trace
        st.session_state.messages = []
    if "model" not in st.session_state:
        st.session_state.model = "deepseek-chat"
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.0


_init_state()


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")
    st.divider()

    _MODEL_OPTIONS = [
        "deepseek-chat",       # DeepSeek-V3 — SOTA, very cheap
        "deepseek-reasoner",   # DeepSeek-R1 — best for complex reasoning
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-3.5-turbo",
    ]
    st.subheader("LLM")
    _current = st.session_state.model if st.session_state.model in _MODEL_OPTIONS else "deepseek-chat"
    st.session_state.model = st.selectbox(
        "Model",
        options=_MODEL_OPTIONS,
        index=_MODEL_OPTIONS.index(_current),
        help="DeepSeek models are OpenAI-compatible and require DEEPSEEK_API_KEY. OpenAI models require OPENAI_API_KEY.",
    )
    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.temperature),
        step=0.1,
        help="0 = deterministic, 1 = more creative.",
    )

    st.divider()
    st.subheader("Session")
    st.code(f"ID: {st.session_state.session_id[:8]}…", language=None)

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        # Also clear in ConversationManager
        try:
            from src.mada.memory import conversation_manager
            conversation_manager.clear_session(st.session_state.session_id)
        except Exception:
            pass
        st.rerun()

    st.divider()
    st.subheader("💡 Sample Questions")
    samples = [
        "What is the total revenue for Q3 2024?",
        "Top 5 products by revenue this year?",
        "What is the return policy for electronics?",
        "Which city has the most orders?",
        "Top products and what do reviews say about them?",
        "What are the shipping timelines to metro cities?",
    ]
    for sample in samples:
        if st.button(sample, use_container_width=True, key=f"sample_{sample[:20]}"):
            st.session_state._pending_query = sample
            st.rerun()


# ── Main chat area ─────────────────────────────────────────────────────────────

st.title("🤖 MADA — Multi-Agent Data Analyst")
st.caption(
    "Ask any business question — structured data queries, policy questions, or both."
)
st.divider()


def _render_message(msg: dict[str, Any]) -> None:
    """Render a single chat message (user or assistant)."""
    role = msg["role"]
    content = msg["content"]
    meta: dict[str, Any] = msg.get("meta", {})

    with st.chat_message(role):
        st.markdown(content)

        if role == "assistant" and meta:
            intent = meta.get("intent", "unknown")
            latency = meta.get("latency_ms", 0)

            # Intent badge + latency
            cols = st.columns([3, 1])
            with cols[0]:
                st.markdown(_badge(intent), unsafe_allow_html=True)
            with cols[1]:
                st.caption(f"⏱ {latency:.0f} ms")

            # ── Routing decision ──────────────────────────────────────────────
            reasoning = meta.get("router_reasoning", "")
            if reasoning:
                with st.expander("🔀 Routing Decision"):
                    st.markdown(f"**Intent:** `{intent}`")
                    st.markdown(f"**Reasoning:** {reasoning}")

            # ── SQL query + result ────────────────────────────────────────────
            sql = meta.get("generated_sql")
            sql_result = meta.get("sql_result")
            if sql:
                with st.expander("🗃️ SQL Query & Results"):
                    st.code(sql, language="sql")
                    if sql_result:
                        st.markdown("**Results:**")
                        st.markdown(sql_result)

            # ── Retrieved document chunks ─────────────────────────────────────
            doc_result = meta.get("doc_result")
            if doc_result and doc_result not in (
                "_No relevant document sections found._",
                "_No document context available._",
            ):
                with st.expander("📄 Retrieved Documents"):
                    st.markdown(doc_result)

            # ── Sources ───────────────────────────────────────────────────────
            sources = meta.get("sources", [])
            if sources:
                with st.expander("📎 Sources"):
                    for src in sources:
                        st.markdown(f"- {src}")

            # ── Agent trace ───────────────────────────────────────────────────
            trace = meta.get("agent_trace", [])
            if trace:
                with st.expander("📊 Agent Trace"):
                    for step in trace:
                        st.markdown(f"`{step}`")


# Render all historical messages
for msg in st.session_state.messages:
    _render_message(msg)


# ── Handle pending query from sidebar sample buttons ──────────────────────────

pending = st.session_state.pop("_pending_query", None)


# ── Chat input ─────────────────────────────────────────────────────────────────

def _run_query(user_input: str) -> None:
    """Execute the pipeline and append result to session messages."""
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input, "meta": {}})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Run the pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                # Apply sidebar settings to config before running
                from src.mada.config import settings as _settings
                _settings.default_model = st.session_state.model
                _settings.temperature = st.session_state.temperature

                from src.mada.graph import run_query
                import time

                t0 = time.perf_counter()
                result = run_query(
                    query=user_input,
                    session_id=st.session_state.session_id,
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                answer = result.get("final_answer", "No answer generated.")
                meta = {
                    "intent": result.get("intent", "unknown"),
                    "router_reasoning": result.get("router_reasoning", ""),
                    "generated_sql": result.get("generated_sql") or None,
                    "sql_result": result.get("sql_result") or None,
                    "doc_result": result.get("doc_result") or None,
                    "sources": result.get("sources", []),
                    "agent_trace": result.get("agent_trace", []),
                    "latency_ms": round(latency_ms, 1),
                }

            except Exception as exc:
                answer = f"❌ Error: {exc}"
                meta = {
                    "intent": "unknown",
                    "router_reasoning": "",
                    "generated_sql": None,
                    "sql_result": None,
                    "doc_result": None,
                    "sources": [],
                    "agent_trace": [f"EXCEPTION: {exc}"],
                    "latency_ms": 0,
                }

        # Render inline (already inside st.chat_message("assistant"))
        st.markdown(answer)

        intent = meta.get("intent", "unknown")
        latency = meta.get("latency_ms", 0)

        cols = st.columns([3, 1])
        with cols[0]:
            st.markdown(_badge(intent), unsafe_allow_html=True)
        with cols[1]:
            st.caption(f"⏱ {latency:.0f} ms")

        reasoning = meta.get("router_reasoning", "")
        if reasoning:
            with st.expander("🔀 Routing Decision"):
                st.markdown(f"**Intent:** `{intent}`")
                st.markdown(f"**Reasoning:** {reasoning}")

        sql = meta.get("generated_sql")
        sql_result = meta.get("sql_result")
        if sql:
            with st.expander("🗃️ SQL Query & Results"):
                st.code(sql, language="sql")
                if sql_result:
                    st.markdown("**Results:**")
                    st.markdown(sql_result)

        doc_result = meta.get("doc_result")
        if doc_result and doc_result not in (
            "_No relevant document sections found._",
            "_No document context available._",
        ):
            with st.expander("📄 Retrieved Documents"):
                st.markdown(doc_result)

        sources = meta.get("sources", [])
        if sources:
            with st.expander("📎 Sources"):
                for src in sources:
                    st.markdown(f"- {src}")

        trace = meta.get("agent_trace", [])
        if trace:
            with st.expander("📊 Agent Trace"):
                for step in trace:
                    st.markdown(f"`{step}`")

    # Persist to session state
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "meta": meta}
    )


# Process pending sample-button query
if pending:
    _run_query(pending)
else:
    # Normal chat input
    user_input = st.chat_input("Ask a business question…")
    if user_input:
        _run_query(user_input)
