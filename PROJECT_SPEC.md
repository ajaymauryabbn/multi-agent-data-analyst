# PROJECT_SPEC.md — Multi-Agent Data Analyst (MADA)
# Implementation Blueprint for Claude Code

> **Purpose**: This document contains every implementation detail needed to build the MADA project from scratch. Follow this spec sequentially — each section builds on the previous one.

---

## 1. PROJECT INITIALIZATION

### 1.1 Create the project with `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68.0", "wheel"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "mada"
version = "0.1.0"
description = "Multi-Agent Data Analyst - LangGraph powered multi-agent system for hybrid SQL + document Q&A"
readme = "README.md"
license = {text = "MIT"}
requires-python = ">=3.10"
authors = [{name = "Ajay Maurya", email = "ajaymauryabbn@gmail.com"}]

dependencies = [
    "langchain>=0.3.0",
    "langchain-openai>=0.2.0",
    "langchain-community>=0.3.0",
    "langgraph>=0.2.0",
    "langchain-chroma>=0.1.0",
    "chromadb>=0.5.0",
    "sentence-transformers>=3.0.0",
    "sqlalchemy>=2.0.0",
    "sqlparse>=0.5.0",
    "openai>=1.40.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "streamlit>=1.38.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",
    "pandas>=2.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.6.0",
    "mypy>=1.11.0",
    "ipykernel>=6.29.0",
    "jupyter>=1.0.0",
    "matplotlib>=3.9.0",
    "seaborn>=0.13.0",
    "tabulate>=0.9.0",
]
ollama = [
    "langchain-ollama>=0.2.0",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
target-version = "py310"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[tool.mypy]
python_version = "3.10"
warn_return_any = true
warn_unused_configs = true
```

### 1.2 Create `.env.example`

```env
# LLM Configuration
OPENAI_API_KEY=sk-your-key-here
DEFAULT_LLM_PROVIDER=openai
DEFAULT_MODEL=gpt-4o-mini
TEMPERATURE=0.0

# Ollama (optional local fallback)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# LangSmith Observability (optional but recommended)
LANGCHAIN_API_KEY=ls-your-key-here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=mada

# Database
DATABASE_URL=sqlite:///./data/ecommerce.db

# ChromaDB
CHROMA_PERSIST_DIR=./data/chroma_db
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Application
LOG_LEVEL=INFO
MAX_RETRIES=2
SQL_EXECUTION_TIMEOUT=10
RETRIEVAL_TOP_K=5
RERANK_TOP_K=3
```

### 1.3 Create `Makefile`

```makefile
.PHONY: setup seed test lint run-api run-ui clean

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install -e ".[dev]"
	cp -n .env.example .env || true

seed:
	python data/seed_database.py

test:
	pytest tests/ -v --cov=src/mada --cov-report=term-missing

lint:
	ruff check src/ tests/
	mypy src/mada/

run-api:
	uvicorn api.main:app --reload --port 8000

run-ui:
	streamlit run streamlit_app/app.py --server.port 8501

clean:
	rm -rf .venv data/ecommerce.db data/chroma_db __pycache__ .pytest_cache
```

---

## 2. DATA LAYER — Build This First

### 2.1 `data/seed_database.py`

This script creates and populates the SQLite database. **This must work standalone with zero dependencies beyond stdlib + sqlite3.**

**Requirements:**
- Generate 500 customers with realistic Indian names and 15 cities (Mumbai, Delhi, Bangalore, Hyderabad, Chennai, Pune, Kolkata, Jaipur, Lucknow, Ahmedabad, Kochi, Chandigarh, Indore, Nagpur, Bhopal)
- Generate 200 products across 5 categories with realistic names, prices in INR (₹):
  - Electronics (₹500 - ₹80,000): Headphones, Smartwatch, Laptop, Tablet, Speaker, Charger, etc.
  - Clothing (₹300 - ₹5,000): T-Shirt, Jeans, Kurta, Jacket, Sneakers, etc.
  - Home (₹200 - ₹15,000): Bedsheet, Pillow, Table Lamp, Cookware Set, etc.
  - Sports (₹400 - ₹10,000): Yoga Mat, Cricket Bat, Running Shoes, Gym Bag, etc.
  - Books (₹100 - ₹2,000): Fiction, Non-fiction, Technical, Self-help, etc.
- Generate 5,000 orders across 12 months of 2024, with seasonal patterns (more orders in Oct-Dec for festive season)
- Each order has 1-5 order items
- Generate 2,000 customer reviews with realistic review text and sentiment
- Status distribution: 70% completed, 10% returned, 10% cancelled, 10% processing
- Payment methods: 40% UPI, 25% credit_card, 20% COD, 15% wallet

**Important**: Use `random.seed(42)` for reproducibility. Include a `if __name__ == "__main__"` block that creates the database at `data/ecommerce.db`.

### 2.2 Sample Documents — `data/documents/`

Create these 5 markdown files with realistic e-commerce content (each 500-1000 words):

**`product_reviews.md`** — Aggregated product review analysis:
```
# Product Review Analysis — Q3 2024

## Electronics
- Headphones: Customers consistently praise sound quality but complain about ear cup comfort after 2+ hours
- Smartwatches: Battery life is the #1 complaint; most users report 2 days vs advertised 5 days
- Laptops: Performance praised, but shipping damage reported in 8% of deliveries
...
(Continue for all 5 categories with specific product mentions matching the DB)
```

**`quarterly_report_q3.md`** — Business performance summary:
```
# Quarterly Business Report — Q3 2024

## Revenue Summary
Total revenue: ₹2.3 Cr (up 15% QoQ). Electronics contributed 45% of revenue.
Top performing product: Wireless Headphones Pro (₹12.5L in Q3).
...
(Include category-wise breakdown, city-wise performance, customer segment analysis)
```

**`return_policy.md`** — Company return/refund policy:
```
# Return & Refund Policy

## General Policy
- 30-day return window for all products
- Electronics: Must be in original packaging with all accessories
- Clothing: Tags must be attached, unworn condition
...
(Detailed policy with category-specific rules, exceptions, process steps)
```

**`shipping_guidelines.md`** — Shipping information:
```
# Shipping Guidelines & Policies

## Delivery Timelines
- Metro cities (Mumbai, Delhi, Bangalore, etc.): 2-3 business days
- Tier-2 cities: 4-5 business days
- Remote areas: 7-10 business days
...
(Include free shipping thresholds, express shipping options, partner details)
```

**`customer_complaints_summary.md`** — Common complaints and resolution:
```
# Customer Complaints Analysis — 2024

## Top Complaint Categories
1. Late Delivery (35% of complaints) — Primarily in tier-2 cities during monsoon season
2. Product Quality Mismatch (25%) — Electronics and Clothing categories most affected
3. Refund Delays (20%) — Average resolution time: 7 days (target: 3 days)
...
(Include resolution rates, escalation patterns, seasonal trends)
```

### 2.3 Evaluation Test Data — `data/eval/`

**`sql_test_questions.json`** — 30 test questions with ground truth SQL:

```json
[
    {
        "id": "sql_001",
        "question": "What is the total revenue for Q3 2024?",
        "difficulty": "easy",
        "expected_sql": "SELECT SUM(total_amount) as total_revenue FROM orders WHERE order_date BETWEEN '2024-07-01' AND '2024-09-30' AND status = 'completed'",
        "expected_result_description": "Single number representing Q3 revenue"
    },
    {
        "id": "sql_002",
        "question": "Which are the top 5 products by revenue?",
        "difficulty": "medium",
        "expected_sql": "SELECT p.name, SUM(oi.quantity * oi.unit_price * (1 - oi.discount_percent/100)) as revenue FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN orders o ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY p.name ORDER BY revenue DESC LIMIT 5",
        "expected_result_description": "5 rows with product name and revenue"
    },
    // ... 28 more covering: aggregations, joins, subqueries, date filters, 
    // HAVING clauses, window functions, CASE statements
    // Difficulty distribution: 10 easy, 12 medium, 8 hard
]
```

**`retrieval_test.json`** — 15 test questions with expected source documents:

```json
[
    {
        "id": "doc_001",
        "question": "What is the return policy for electronics?",
        "expected_source": "return_policy.md",
        "expected_keywords": ["30-day", "original packaging", "accessories"]
    },
    // ... 14 more covering each document
]
```

**`hybrid_test.json`** — 10 test questions requiring both SQL + documents:

```json
[
    {
        "id": "hybrid_001",
        "question": "What are the top 3 products by revenue and what do customer reviews say about them?",
        "expected_agents": ["sql_agent", "doc_agent"],
        "expected_sql_tables": ["order_items", "products", "orders"],
        "expected_doc_source": "product_reviews.md"
    },
    // ... 9 more hybrid scenarios
]
```

---

## 3. CONFIGURATION — `src/mada/config.py`

```python
"""Centralized configuration using pydantic-settings."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    default_llm_provider: Literal["openai", "ollama"] = "openai"
    default_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    
    # LangSmith
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_tracing_v2: bool = False
    langchain_project: str = "mada"
    
    # Database
    database_url: str = "sqlite:///./data/ecommerce.db"
    
    # ChromaDB
    chroma_persist_dir: str = "./data/chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Application
    log_level: str = "INFO"
    max_retries: int = 2
    sql_execution_timeout: int = 10
    retrieval_top_k: int = 5
    rerank_top_k: int = 3
    
    model_config = {"env_file": ".env", "extra": "ignore"}


# Singleton
settings = Settings()
```

---

## 4. CORE AGENTS — `src/mada/agents/`

### 4.1 `agents/router.py` — Intent Classification

**Behavior:**
- Takes a user query and classifies it as `sql_only`, `doc_only`, or `hybrid`
- Uses an LLM call with a structured output parser (Pydantic model)
- Considers chat history for follow-up queries ("How about Q2?" → should inherit previous intent context)

**Router Prompt** (put in `utils/prompts.py`):
```
You are a query intent classifier for a business data system.

Given a user query, classify it into one of three categories:
- "sql_only": The query asks for specific data, numbers, rankings, aggregations, or trends that exist in a structured database (e.g., revenue, orders, customer counts, product rankings)
- "doc_only": The query asks about policies, guidelines, qualitative analysis, procedures, or general knowledge (e.g., return policy, shipping guidelines, review summaries)
- "hybrid": The query requires BOTH structured data AND document context to answer completely (e.g., "top products by revenue AND what reviews say about them")

Consider the chat history for context — if a follow-up query references a previous data question, it likely needs the same agents.

Query: {query}
Chat History: {chat_history}

Respond with a JSON object:
{{
    "intent": "sql_only" | "doc_only" | "hybrid",
    "reasoning": "brief explanation of classification",
    "sql_needed": true/false,
    "doc_needed": true/false
}}
```

**Implementation:**
- Use `ChatOpenAI` with `temperature=0`
- Parse output with `PydanticOutputParser` into a `RouterOutput` model
- Fallback: if parsing fails, default to `hybrid` (safest option)

### 4.2 `agents/sql_agent.py` — Text-to-SQL

**Behavior:**
1. Receive the user query + schema context
2. Generate SQL using LLM with few-shot examples
3. Validate SQL syntax using `sqlparse`
4. Execute against the database
5. If execution fails: pass error message back to LLM for retry (up to `max_retries`)
6. Return: generated SQL, execution results, execution status

**SQL Generation Prompt** (put in `utils/prompts.py`):
```
You are an expert SQL query generator for a SQLite e-commerce database.

DATABASE SCHEMA:
{schema}

RULES:
1. Generate ONLY valid SQLite-compatible SQL
2. Always use table aliases for clarity
3. For revenue calculations, use: SUM(oi.quantity * oi.unit_price * (1 - oi.discount_percent/100))
4. Filter by status = 'completed' for revenue/sales queries unless explicitly asked otherwise
5. Use DATE functions for date filtering: e.g., WHERE order_date BETWEEN '2024-07-01' AND '2024-09-30'
6. If the query is ambiguous, make reasonable assumptions and state them
7. NEVER use DELETE, UPDATE, INSERT, DROP, ALTER, or any DDL/DML statements
8. Limit results to 20 rows unless the user specifies otherwise

FEW-SHOT EXAMPLES:
Q: "Total revenue by category"
SQL: SELECT p.category, SUM(oi.quantity * oi.unit_price * (1 - oi.discount_percent/100)) as revenue
FROM order_items oi
JOIN products p ON oi.product_id = p.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.status = 'completed'
GROUP BY p.category
ORDER BY revenue DESC

Q: "Top 10 customers by order count"
SQL: SELECT c.name, c.city, COUNT(o.order_id) as order_count
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
WHERE o.status = 'completed'
GROUP BY c.customer_id, c.name, c.city
ORDER BY order_count DESC
LIMIT 10

USER QUERY: {query}

Generate the SQL query. Return ONLY the SQL, no explanation.
```

**Schema Serialization Function:**
```python
def get_schema_string(engine) -> str:
    """Serialize database schema into a string for the LLM prompt."""
    # For each table: table name, columns with types, sample 3 rows
    # Format:
    # Table: customers
    # Columns: customer_id (INTEGER, PK), name (TEXT), email (TEXT), ...
    # Sample rows:
    # | 1 | Rahul Sharma | rahul@email.com | Mumbai | ...
```

**SQL Validation:**
```python
def validate_sql(sql: str) -> tuple[bool, str]:
    """Validate SQL safety and syntax."""
    # 1. Check for dangerous keywords (DROP, DELETE, UPDATE, INSERT, ALTER)
    # 2. Parse with sqlparse to check syntax
    # 3. Ensure it's a SELECT statement
    # Return (is_valid, error_message)
```

**Key Implementation Details:**
- Wrap the SQL executor as a `@tool` decorated LangChain tool
- Use SQLAlchemy for database connection with `text()` for raw SQL
- Set a query timeout to prevent runaway queries
- Return results as a pandas DataFrame converted to markdown table string

### 4.3 `agents/doc_agent.py` — Document Retrieval

**Behavior:**
1. Receive the user query
2. Search ChromaDB for top-k relevant chunks
3. (Optional) Re-rank results using cross-encoder
4. Format results with source citations
5. Return: retrieved chunks, source documents, relevance scores

**Implementation Details:**

**Document Ingestion** (should be a separate function, called once during setup):
```python
def ingest_documents(docs_dir: str, chroma_dir: str):
    """Load markdown documents, chunk them, and store in ChromaDB."""
    # 1. Load all .md files from docs_dir
    # 2. Split using RecursiveCharacterTextSplitter:
    #    - chunk_size=500
    #    - chunk_overlap=50
    #    - separators=["\n## ", "\n### ", "\n\n", "\n", " "]
    # 3. Add metadata: source filename, section header, chunk index
    # 4. Create ChromaDB collection with sentence-transformer embeddings
    # 5. Persist to chroma_dir
```

**Retrieval Function:**
```python
def retrieve_documents(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve relevant document chunks from ChromaDB."""
    # 1. Query ChromaDB collection
    # 2. Return list of {content, source, score, metadata}
```

**Re-ranking (Optional Enhancement):**
```python
def rerank_results(query: str, results: list[dict], top_k: int = 3) -> list[dict]:
    """Re-rank retrieved results using cross-encoder."""
    # Use sentence_transformers.CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    # Score each (query, chunk) pair
    # Return top_k by cross-encoder score
```

**Citation Formatting:**
```python
def format_with_citations(results: list[dict]) -> str:
    """Format retrieved chunks with source citations."""
    # Format: "According to [Return Policy]: ..."
    # Include source filename and section for each chunk
```

### 4.4 `agents/synthesizer.py` — Result Merger

**Behavior:**
1. Receive SQL results (if any) and document results (if any)
2. Merge into a coherent answer
3. Handle conflicts (e.g., SQL says revenue is X, document says Y)
4. Add proper source attribution
5. Format for readability

**Synthesizer Prompt:**
```
You are a data analyst synthesizing information from multiple sources to answer a business question.

USER QUERY: {query}

SQL RESULTS:
{sql_results}

DOCUMENT CONTEXT:
{doc_results}

INSTRUCTIONS:
1. Combine the structured data and document context into a coherent answer
2. If there are numerical values from SQL, present them clearly (use formatting like ₹ for currency)
3. If document context provides qualitative insights, weave them naturally with the data
4. If SQL results and documents conflict, flag the discrepancy and present both
5. Always cite your sources: "[From Database]" for SQL results, "[From: filename.md]" for documents
6. If either source returned no results, acknowledge it and answer with what's available
7. Be concise but complete

Provide your synthesized answer:
```

---

## 5. LANGGRAPH ORCHESTRATION — `src/mada/graph/`

### 5.1 `graph/state.py` — State Definition

```python
"""LangGraph state schema for the multi-agent system."""

from typing import TypedDict, Literal, Annotated
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    """State passed between all nodes in the graph."""
    
    # Input
    query: str
    chat_history: Annotated[list, add_messages]
    
    # Router output
    intent: Literal["sql_only", "doc_only", "hybrid", "unknown"]
    router_reasoning: str
    
    # SQL Agent output
    generated_sql: str
    sql_result: str           # Markdown table or error message
    sql_success: bool
    sql_error: str
    
    # Doc Agent output
    retrieved_chunks: list[dict]  # [{content, source, score}]
    doc_result: str              # Formatted text with citations
    
    # Synthesizer output
    final_answer: str
    sources: list[str]           # List of all sources used
    
    # Observability
    agent_trace: list[str]       # Log of decisions made
    error: str                   # Global error message if any
```

### 5.2 `graph/nodes.py` — Node Functions

Each function takes `GraphState` and returns a partial `GraphState` update:

```python
def route_query(state: GraphState) -> GraphState:
    """Node: Classify query intent."""
    # Call router agent
    # Update state with intent, router_reasoning
    # Append to agent_trace

def execute_sql_agent(state: GraphState) -> GraphState:
    """Node: Generate and execute SQL."""
    # Call sql_agent
    # Update state with generated_sql, sql_result, sql_success, sql_error
    # Append to agent_trace

def execute_doc_agent(state: GraphState) -> GraphState:
    """Node: Retrieve and rank documents."""
    # Call doc_agent
    # Update state with retrieved_chunks, doc_result
    # Append to agent_trace

def synthesize_answer(state: GraphState) -> GraphState:
    """Node: Merge results into final answer."""
    # Call synthesizer
    # Update state with final_answer, sources
    # Append to agent_trace

def handle_error(state: GraphState) -> GraphState:
    """Node: Handle errors gracefully."""
    # Generate user-friendly error message
    # Update state with final_answer containing error explanation
```

### 5.3 `graph/builder.py` — Graph Construction

```python
def build_graph() -> CompiledGraph:
    """Build and compile the LangGraph state machine."""
    
    from langgraph.graph import StateGraph, END
    
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("router", route_query)
    workflow.add_node("sql_agent", execute_sql_agent)
    workflow.add_node("doc_agent", execute_doc_agent)
    workflow.add_node("synthesizer", synthesize_answer)
    workflow.add_node("error_handler", handle_error)
    
    # Set entry point
    workflow.set_entry_point("router")
    
    # Conditional edges from router
    def route_decision(state: GraphState) -> str:
        if state.get("error"):
            return "error_handler"
        intent = state["intent"]
        if intent == "sql_only":
            return "sql_agent"
        elif intent == "doc_only":
            return "doc_agent"
        elif intent == "hybrid":
            return "sql_agent"  # SQL first, then doc
        else:
            return "error_handler"
    
    workflow.add_conditional_edges("router", route_decision, {
        "sql_agent": "sql_agent",
        "doc_agent": "doc_agent",
        "error_handler": "error_handler",
    })
    
    # SQL agent → synthesizer (for sql_only) or doc_agent (for hybrid)
    def after_sql(state: GraphState) -> str:
        if state["intent"] == "hybrid":
            return "doc_agent"
        return "synthesizer"
    
    workflow.add_conditional_edges("sql_agent", after_sql, {
        "doc_agent": "doc_agent",
        "synthesizer": "synthesizer",
    })
    
    # Doc agent → synthesizer
    workflow.add_edge("doc_agent", "synthesizer")
    
    # Terminal nodes
    workflow.add_edge("synthesizer", END)
    workflow.add_edge("error_handler", END)
    
    return workflow.compile()
```

**Graph Visualization** (for the notebook):
```python
graph = build_graph()
print(graph.get_graph().draw_mermaid())
# Save as PNG for README:
# graph.get_graph().draw_mermaid_png(output_file_path="docs/graph.png")
```

---

## 6. TOOLS — `src/mada/tools/`

### 6.1 `tools/sql_tool.py`

```python
from langchain_core.tools import tool
from sqlalchemy import create_engine, text
import pandas as pd

@tool
def execute_sql_query(sql: str) -> str:
    """Execute a SQL query against the e-commerce database and return results as a markdown table."""
    # 1. Validate SQL (call validators.validate_sql)
    # 2. Create engine from settings.database_url
    # 3. Execute with timeout
    # 4. Convert result to pandas DataFrame
    # 5. Return df.to_markdown() or error string
```

### 6.2 `tools/retriever_tool.py`

```python
@tool
def search_documents(query: str) -> str:
    """Search company documents for relevant information about policies, reviews, and reports."""
    # 1. Load ChromaDB collection
    # 2. Query with top_k
    # 3. Optional: re-rank
    # 4. Format with citations
    # 5. Return formatted string
```

### 6.3 `tools/validators.py`

```python
import sqlparse

DANGEROUS_KEYWORDS = {"DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE", "GRANT", "REVOKE"}

def validate_sql(sql: str) -> tuple[bool, str]:
    """Validate SQL is safe and syntactically correct."""
    # Check for dangerous keywords
    # Parse with sqlparse
    # Ensure it's SELECT only
    # Return (True, "") or (False, "error description")

def parse_sql_result(result, max_rows: int = 20) -> str:
    """Convert SQL result to readable markdown table."""
```

---

## 7. UTILITY MODULES — `src/mada/utils/`

### 7.1 `utils/prompts.py`
Centralize ALL prompt templates here as string constants:
- `ROUTER_PROMPT`
- `SQL_GENERATION_PROMPT`
- `SQL_RETRY_PROMPT`
- `SYNTHESIZER_PROMPT`
- Each prompt should use `{variable}` placeholders for `.format()` calls

### 7.2 `utils/logging_config.py`
```python
import logging
import json

def setup_logging(level: str = "INFO"):
    """Configure structured JSON logging."""
    # Use standard logging with JSON formatter
    # Include: timestamp, level, module, message, extra fields
```

### 7.3 `utils/callbacks.py`
```python
from langchain_core.callbacks import BaseCallbackHandler

class AgentTraceCallback(BaseCallbackHandler):
    """Callback to trace agent decisions for observability."""
    
    def __init__(self):
        self.trace = []
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.trace.append({"event": "llm_start", "model": serialized.get("name")})
    
    def on_tool_start(self, serialized, input_str, **kwargs):
        self.trace.append({"event": "tool_start", "tool": serialized.get("name")})
    
    # ... etc
```

---

## 8. FastAPI — `api/`

### 8.1 `api/schemas.py`
```python
from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"

class QueryResponse(BaseModel):
    answer: str
    intent: str
    sources: list[str]
    generated_sql: str | None = None
    agent_trace: list[str]
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    version: str
    db_connected: bool
    chroma_ready: bool
```

### 8.2 `api/main.py`
```python
from fastapi import FastAPI
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: build graph, verify DB, verify ChromaDB
    yield
    # Shutdown: cleanup

app = FastAPI(
    title="MADA - Multi-Agent Data Analyst",
    version="0.1.0",
    lifespan=lifespan,
)
```

### 8.3 `api/routes.py`
- `POST /api/query` — Main query endpoint with timing
- `GET /api/trace/{session_id}` — Get last agent trace
- `GET /api/health` — Health check
- `GET /api/schema` — Return database schema info

---

## 9. STREAMLIT APP — `streamlit_app/app.py`

**Features:**
- Chat interface with `st.chat_message`
- Sidebar with:
  - LLM provider toggle (OpenAI / Ollama)
  - Model selection dropdown
  - Temperature slider
  - "Clear History" button
- For each response, show expandable sections:
  - 🔀 **Routing Decision**: intent + reasoning
  - 🗃️ **SQL Query**: syntax-highlighted SQL (if used)
  - 📄 **Retrieved Documents**: source chunks with scores (if used)
  - 📊 **Agent Trace**: step-by-step decision log
- Session state for conversation memory

---

## 10. TESTS — `tests/`

### 10.1 `tests/conftest.py`
```python
import pytest
from sqlalchemy import create_engine

@pytest.fixture
def test_db():
    """Create an in-memory SQLite DB with test data."""
    engine = create_engine("sqlite:///:memory:")
    # Create tables and insert minimal test data (5 customers, 10 products, 20 orders)
    yield engine
    engine.dispose()

@pytest.fixture
def test_chroma():
    """Create an in-memory ChromaDB collection with test documents."""
    # Ingest 2 small test documents
    yield collection

@pytest.fixture
def mock_llm():
    """Mock LLM that returns predefined responses."""
    # Use langchain's FakeLLM or a simple mock
```

### 10.2 Test Coverage Requirements

**`test_router.py`** (5+ tests):
- Classifies "total revenue" as `sql_only`
- Classifies "return policy" as `doc_only`
- Classifies "top products and their reviews" as `hybrid`
- Handles empty query gracefully
- Follow-up query inherits context

**`test_sql_agent.py`** (8+ tests):
- Generates valid SQL for simple aggregation
- Generates valid SQL for multi-table join
- Validates dangerous SQL is rejected (DROP, DELETE)
- Retries on execution error with error context
- Returns markdown table for successful queries
- Handles empty result sets
- Respects row limit
- Times out on long queries

**`test_doc_agent.py`** (5+ tests):
- Retrieves relevant chunks for policy question
- Returns correct source document attribution
- Re-ranking improves relevance order
- Handles query with no matching documents
- Citation format is correct

**`test_synthesizer.py`** (5+ tests):
- Merges SQL + doc results coherently
- Handles SQL-only results
- Handles doc-only results
- Flags conflicts between sources
- Includes source attribution

**`test_graph.py`** (5+ tests):
- Full graph execution for sql_only query
- Full graph execution for doc_only query
- Full graph execution for hybrid query
- Error handling node triggered on failure
- Conversation memory works across invocations

**`test_api.py`** (4+ tests):
- POST /api/query returns valid response
- GET /api/health returns status
- Invalid query returns 422
- Session memory persists

---

## 11. DOCKER — `docker/`

### `docker/Dockerfile`
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
COPY data/ data/
COPY api/ api/
COPY streamlit_app/ streamlit_app/

RUN pip install --no-cache-dir ".[dev]"
RUN python data/seed_database.py

EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `docker/docker-compose.yml`
```yaml
version: '3.8'
services:
  mada-api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    ports:
      - "8000:8000"
    env_file: ../.env
    volumes:
      - ../data:/app/data

  mada-ui:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    command: streamlit run streamlit_app/app.py --server.port 8501 --server.address 0.0.0.0
    ports:
      - "8501:8501"
    env_file: ../.env
    volumes:
      - ../data:/app/data

  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama

volumes:
  ollama_data:
```

---

## 12. GITHUB ACTIONS — `.github/workflows/`

### `test.yml`
```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install -e ".[dev]"
      - run: python data/seed_database.py
      - run: pytest tests/ -v --cov=src/mada
```

### `lint.yml`
```yaml
name: Lint
on: [push, pull_request]
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install ruff mypy
      - run: ruff check src/ tests/
```

---

## 13. IMPLEMENTATION ORDER

Follow this exact order when building the project:

### Phase 1: Foundation (Day 1-2)
1. Create project structure (all directories + `__init__.py` files)
2. Create `pyproject.toml`, `.env.example`, `Makefile`
3. Build `data/seed_database.py` and run it — verify DB is correct
4. Write all 5 markdown documents in `data/documents/`
5. Create all eval JSON files in `data/eval/`
6. Implement `src/mada/config.py`
7. Implement `src/mada/utils/prompts.py` with all prompt templates
8. Implement `src/mada/utils/logging_config.py`

### Phase 2: Individual Agents (Day 3-5)
9. Build `tools/validators.py` (SQL validation)
10. Build `tools/sql_tool.py` (SQL execution)
11. Build `agents/sql_agent.py` — test with notebook `02_sql_agent_dev.ipynb`
12. Build `tools/retriever_tool.py` (ChromaDB retrieval)
13. Build `agents/doc_agent.py` — test with notebook `03_doc_agent_dev.ipynb`
14. Build `agents/router.py` — test intent classification
15. Build `agents/synthesizer.py` — test with mock inputs

### Phase 3: Orchestration (Day 6-7)
16. Implement `graph/state.py`
17. Implement `graph/nodes.py`
18. Implement `graph/builder.py`
19. Build and test full graph — use notebook `04_langgraph_orchestration.ipynb`
20. Add conversation memory in `memory/conversation.py`

### Phase 4: Interfaces (Day 8-9)
21. Build FastAPI app (`api/`)
22. Build Streamlit app (`streamlit_app/app.py`)

### Phase 5: Evaluation & Polish (Day 10-12)
23. Implement evaluation modules (`evaluation/`)
24. Run evaluations — notebook `05_evaluation_analysis.ipynb`
25. Create demo notebook `06_demo_walkthrough.ipynb`
26. Write all tests
27. Set up Docker
28. Set up GitHub Actions
29. Update README with actual evaluation results

---

## 14. CRITICAL IMPLEMENTATION NOTES

### For Claude Code:

1. **Always use `langchain-chroma`** (not raw `chromadb`) for vector store integration with LangChain.

2. **SQLite-specific SQL**: The bundled DB is SQLite. Ensure SQL generation prompt specifies SQLite compatibility (no `ILIKE`, use `LIKE` instead; no `EXTRACT()`, use `strftime()` for dates).

3. **LangGraph state updates**: Node functions should return `dict` with only the keys they're updating, not the full state. LangGraph merges automatically.

4. **Prompt templates**: Keep ALL prompts in `utils/prompts.py`. Never hardcode prompts in agent files. This makes them easy to tune and test.

5. **Error boundaries**: Every agent should have try/except blocks. Errors should update the state's `error` field AND `agent_trace`, not crash the graph.

6. **ChromaDB persistence**: Always persist ChromaDB to disk at `chroma_persist_dir`. Include a check in the doc_agent: if collection doesn't exist, run ingestion first.

7. **Testing without API keys**: Tests should use mocked LLMs. Never require real API keys for `pytest` to pass. Use `@pytest.mark.integration` for tests that need real APIs.

8. **Indian currency**: All monetary values in prompts and outputs should use ₹ (INR) formatting.

9. **Notebook kernel**: All notebooks should specify `mada` as the kernel name. Include a cell at the top that does `%load_ext autoreload` and `%autoreload 2` for hot-reloading during development.

10. **Git hygiene**: Add a `.gitignore` that excludes `.env`, `data/ecommerce.db`, `data/chroma_db/`, `__pycache__/`, `.venv/`, `*.pyc`, `.pytest_cache/`, `htmlcov/`.
