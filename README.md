# OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse predicts live food-delivery delay and SLA breach risk (`OrderPulseNet`), retrieves exact refund & SLA policy clauses (`HybridRetriever`), and resolves customer disputes safely inside 6-layer deterministic guardrails served via async FastAPI.

## Quickstart (< 5 Commands)

```bash
uv venv --python 3.12 && make install
cp .env.example .env  # optionally add LLM_API_KEY or run offline fallback / local Ollama
make dev-data && make data   # or place Kaggle orders_base.csv in data/raw/orders_base.csv
make train && make eval
make serve
```

## Architecture

1. **Data & Feature Layer (`orderpulse/data`, `orderpulse/features`)**: Vectorised, leak-free Pandas pipeline over 6 relational tables (`orders`, `restaurants`, `prep_logs`, `rider_pings`, `support_tickets`, `policy_clauses`) using `closed='left'` rolling windows and `pd.merge_asof(..., allow_exact_matches=False)`.
2. **Deep Learning Layer (`orderpulse/models`)**: Multi-input, multi-task `OrderPulseNet` (entity embeddings + 32 dense features + cached MiniLM kitchen-note embeddings) trained with Huber loss + weighted BCE and post-hoc `TemperatureScaler` calibration.
3. **Policy RAG & Agent Layer (`orderpulse/rag`, `orderpulse/agent`)**: FAISS `IndexFlatIP` + `BM25Okapi` hybrid retriever, LangGraph state machine, 4 Pydantic-validated tools, 6-layer guardrails, and deterministic fallback.
4. **Serving & Evaluation (`orderpulse/api`, `orderpulse/evaluation`)**: Async FastAPI (`/v1/risk/score`, `/v1/agent/resolve`, `/v1/agent/resolve/stream`, `/v1/health`, `/metrics`), PSI drift checks, and 50-user load testing.

## Results Summary

> Metrics below were measured on the 45,593-row schema-exact synthetic dev dataset (`make dev-data`) and 12-file SOP corpus (`data/policies/`). Drop the Kaggle CSV into `data/raw/orders_base.csv` and re-run `make data train eval` to evaluate on real Kaggle orders.

| Metric | PRD Target | Measured |
| :--- | :--- | :--- |
| Delay Regression MAE / RMSE | `<= 4.0` / `<= 6.0 min` | **2.688** / **5.1167 min** (`-22.34%` vs best baseline `3.461`) |
| SLA Breach PR-AUC / F1 | `>= 0.70` / `>= 0.65` | **0.9571** / **0.8503** |
| Calibrated ECE (`T` scaling) | `<= 0.05` | **0.0357** (`T = 1.2788`) |
| Policy Retrieval Recall@3 / HitRate@3 (`alpha=0.7`) | `>= 0.90` HitRate@3 | **0.85** / **0.90** (`MRR = 0.7847`, `P95 = 9.66 ms`) |
| Agent Tool-Call Accuracy / Compliance | `>= 90%` / `100%` | **100%** (`120/120`) / **100.0%** (`₹0` leakage) |
| Prompt-Injection Block Rate (40 attacks) | `100%` | **100.0%** (`40/40`) |
| North Star Net Refund Cost / 1k Orders | `>= 20%` lower | **-50.37%** (`₹66,400.0` vs `₹133,800.0` baseline) |
| API Latency (`/v1/risk/score` batch=1, `/v1/agent/resolve` 50-user) | `< 40 ms` P95, `< 3.5 s` P95 | **1.5 ms** P95, **313.84 ms** P50 / **616.46 ms** P95 (`0` errors) |
| Code Quality (`ruff`, `mypy --strict`, `pytest --cov`) | 0 errors, `>= 80%` | **0 errors**, **31/31 tests passed (`81.8%` coverage)** |
