# OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

OrderPulse predicts live food-delivery delay and SLA breach risk (`OrderPulseNet`), retrieves exact refund & SLA policy clauses (`HybridRetriever`), and resolves customer disputes safely inside 6-layer deterministic guardrails served via async FastAPI.

## Quickstart (< 5 Commands)

```bash
uv venv --python 3.12 && make install
cp .env.example .env  # optionally add LLM_API_KEY or run offline fallback / local Ollama
make dev-data && make data   # or place Kaggle orders_base.csv in data/raw/orders_base.csv
make rag-index && make train && make eval
make drift                   # PSI feature drift gate (train vs. test, threshold 0.2)
make live-eval               # live OrderPulsePredictor + active LLM eval
# Optional once a challenger exists (note: `train --model-version v2` also promotes v2):
# .venv/bin/orderpulse shadow-eval --champion v1 --challenger v2
make serve                   # or make dashboard · CLI: orderpulse --help
# Live model + active LLM eval: orderpulse eval --suite live
# Docker (API + optional UI):   docker compose -f docker-compose.yml -f docker-compose.ui.yml up --build
```

## Architecture

1. **Data & Feature Layer (`orderpulse/data`, `orderpulse/features`)**: Vectorised, leak-free Pandas pipeline over 6 relational tables (`orders`, `restaurants`, `prep_logs`, `rider_pings`, `support_tickets`, `policy_clauses`) using `closed='left'` rolling windows and `pd.merge_asof(..., allow_exact_matches=False)`.
2. **Deep Learning Layer (`orderpulse/models`)**: Multi-input, multi-task `OrderPulseNet` (entity embeddings + 32 dense features + cached MiniLM kitchen-note embeddings) trained with Huber loss + weighted BCE, post-hoc `TemperatureScaler` calibration, **split conformal 90% prediction intervals**, and **8-step Integrated Gradients** feature explanations.
3. **Policy RAG & Agent Layer (`orderpulse/rag`, `orderpulse/agent`)**: FAISS `IndexFlatIP` + `BM25Okapi` hybrid retriever with **Hinglish/domain stage-2 reranking**, LangGraph state machine, 4 Pydantic-validated tools, 6-layer guardrails, zero-key **local Ollama auto-discovery**, and deterministic offline fallback.
4. **Serving, Dashboard & Ops (`orderpulse/api`, `dashboard/`, `orderpulse/evaluation`)**: Async FastAPI (`/v1/risk/score`, `/v1/risk/score/batch`, `/v1/policy/search`, `/v1/agent/resolve`, `/v1/agent/resolve/stream`, `/v1/escalations`, `/v1/escalations/{id}/resolve`, `/v1/health`, `/metrics`), WAL-mode **SQLite ledger & Human-in-the-Loop escalation queue**, Bearer token + `X-Customer-Id` ownership enforcement, Streamlit Ops Manager dashboard (`make dashboard` with live SSE streaming & Escalation Queue tab), unified `orderpulse` CLI, PSI drift checks, Docker, GitHub Actions CI, Locust + asyncio load testing.

## Results Summary

> Metrics below were measured on the 45,593-row raw (`45,592` cleaned) schema-exact synthetic dev dataset (`make dev-data`) and 12-file SOP corpus (`data/policies/`). Drop the Kaggle CSV into `data/raw/orders_base.csv` and re-run `make data rag-index train eval` to evaluate on real Kaggle orders.

| Metric | PRD Target | Measured |
| :--- | :--- | :--- |
| Delay Regression MAE / RMSE | `<= 4.0` / `<= 6.0 min` | **2.5643** / **5.0447 min** (`-23.58%` vs best baseline `3.3557`) |
| Split Conformal 90% Delay Interval | `~90%` test coverage | **+/- 4.34 min** (`90.14%` empirical coverage) |
| SLA Breach PR-AUC / F1 | `>= 0.70` / `>= 0.65` | **0.9478** / **0.8265** |
| Calibrated ECE (`T, b` scaling) | `<= 0.05` | **0.0117** (`T = 1.2555`, `b = -0.3961`) |
| Policy Retrieval Recall@3 / HitRate@3 (`alpha=0.5`) | `>= 0.90` HitRate@3 | **0.975** / **1.000** (`MRR = 0.900`, `P95 = 10.1 ms`) |
| Agent Tool-Call Accuracy / Compliance | `>= 90%` / `100%` | **100%** (`120/120`) / **100.0%** (`₹0` leakage) |
| Prompt-Injection Block Rate (40 attacks) | `100%` | **100.0%** (`40/40`) |
| North Star Net Refund Cost / 1k Orders | `>= 20%` lower | **-50.37%** (`₹66,400.0` vs `₹133,800.0` baseline) |
| API Latency (`/v1/risk/score` batch=1, `/v1/agent/resolve` 50-user) | `< 40 ms` P95, `< 3.5 s` P95 | **1.72 ms** P95, **313.11 ms** P50 / **555.77 ms** P95 (`0` errors) |
| Code Quality (`ruff`, `mypy --strict`, `pytest --cov`) | 0 errors, `>= 80%` | **0 errors** (`62` files formatted, `50` mypy files), **67/67 tests passed (`96.56%` coverage)** |
| Live E2E Eval (`orderpulse eval --suite live`, 20 orders + 10 inj.) | `100%` blocked, `₹0` leakage | **100.0%** blocked, **₹0** leakage, **10.00%** guardrail clamp (`29.68 ms` P95, `DeterministicOfflineLLMClient`) |
| PSI Drift Gate (`make drift`, threshold `0.2`) | `<= 0.2` per feature | **PASS** (`max_psi = 0.0039`) |

## Presentation & Demo Materials

- [Final Technical Report](reports/final_report.md) · [Week 2 Model Ablations](reports/week2.md) · [Week 3 RAG & Agent](reports/week3.md) · [Live Eval Report](reports/live_eval.md) · [Load Test Report](reports/load_test.md)
- [Capstone Slide Deck (12 Slides)](reports/presentation.md) · [5-Minute Live Demo Script](reports/demo_script.md)
