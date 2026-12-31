.PHONY: install dev-data data rag-index train eval live-eval shadow-eval drift serve dashboard test lint format typecheck check clean all

VENV ?= $(if $(UV_PROJECT_ENVIRONMENT),$(UV_PROJECT_ENVIRONMENT),.venv)
PYTHON ?= $(VENV)/bin/python
UV ?= uv

install:
	$(UV) sync --locked --all-extras

dev-data:
	$(PYTHON) -m orderpulse.data.dev_seed

data:
	$(PYTHON) -m orderpulse.features.pipeline

rag-index:
	$(PYTHON) -m orderpulse.rag.index

train:
	$(PYTHON) -m orderpulse.models.trainer

eval:
	$(PYTHON) -m orderpulse.evaluation.model_eval
	$(PYTHON) -m orderpulse.evaluation.rag_eval
	$(PYTHON) -m orderpulse.evaluation.agent_eval

live-eval:
	$(PYTHON) -m orderpulse.evaluation.live_eval

shadow-eval:
	$(PYTHON) -m orderpulse.models.shadow --challenger "$${CHALLENGER:-v1}"

drift:
	$(PYTHON) -m orderpulse.evaluation.drift

serve:
	$(PYTHON) -m uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000

dashboard:
	PYTHONPATH=. $(PYTHON) -m streamlit run dashboard/app.py --server.port 8501

test:
	$(PYTHON) -m pytest -q --cov=orderpulse

lint:
	$(VENV)/bin/ruff check orderpulse tests dashboard
	$(VENV)/bin/ruff format --check orderpulse tests dashboard

format:
	$(VENV)/bin/ruff check --fix orderpulse tests dashboard
	$(VENV)/bin/ruff format orderpulse tests dashboard

typecheck:
	$(VENV)/bin/mypy --strict orderpulse/

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov coverage.xml reports/.DS_Store
	find orderpulse tests dashboard -name "__pycache__" -type d -exec rm -rf {} +

all: data train eval serve
