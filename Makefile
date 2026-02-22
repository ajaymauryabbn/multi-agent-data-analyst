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
