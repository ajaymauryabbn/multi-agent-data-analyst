"""Centralized configuration using pydantic-settings."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # ── LLM ──────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    default_llm_provider: Literal["openai", "ollama", "deepseek"] = "deepseek"
    default_model: str = "deepseek-chat"
    temperature: float = 0.0

    # ── DeepSeek ──────────────────────────────────────────────────────────────
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = "https://api.deepseek.com"

    # ── Ollama (optional local fallback) ─────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # ── LangSmith observability ───────────────────────────────────────────────
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_tracing_v2: bool = False
    langchain_project: str = "mada"

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "sqlite:///./data/ecommerce.db"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ── Application ───────────────────────────────────────────────────────────
    log_level: str = "INFO"
    max_retries: int = 2
    sql_execution_timeout: int = 10
    retrieval_top_k: int = 5
    rerank_top_k: int = 3

    model_config = {"env_file": ".env", "extra": "ignore"}


# Module-level singleton — import this everywhere.
settings = Settings()
