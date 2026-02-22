# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build tools for packages that compile C extensions.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
# Pre-install all deps into a virtualenv so the final stage stays slim.
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -e ".[dev]"


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Bring in installed packages from builder.
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source.
COPY src/      src/
COPY api/      api/
COPY streamlit_app/ streamlit_app/
COPY data/     data/
COPY pyproject.toml .

# Create the SQLite database (idempotent — safe to re-run).
RUN python data/seed_database.py

# Expose API + UI ports.
EXPOSE 8000 8501

# Default command: FastAPI server.
# Override with `docker run … streamlit run streamlit_app/app.py` for the UI.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
