# OrderPulse — Final Capstone Technical Report

## 1. Executive Summary
OrderPulse combines a vectorised, leak-free Pandas pipeline, a multi-input PyTorch network (`OrderPulseNet`) with temperature + bias scaling calibration, split conformal 90% delay intervals, and 8-step Integrated Gradients explanations, a hybrid FAISS + BM25 + Stage-2 reranked Policy RAG system, a 6-layer guarded LangGraph resolution agent served via async FastAPI with a WAL-mode SQLite ledger and Human-in-the-Loop escalation queue, and an Ops Manager Streamlit dashboard (`make dashboard` / `orderpulse dashboard`).

> **Dataset Provenance Note:** End-to-end metrics below were produced on the 45,593-row raw (`45,592` cleaned) schema-exact synthetic dev dataset (`make dev-data`) mirroring `gauravmalik26/food-delivery-dataset`, plus the 12-file SOP corpus (`data/policies/`). Replacing `data/raw/orders_base.csv` with the real Kaggle CSV and running `make data rag-index train eval live-eval drift` regenerates all metrics seamlessly.

## 2. Model Performance (`OrderPulseNet`)
- **Delay Regression MAE / RMSE:** `2.5643 min` / `5.0447 min` (`23.58%` improvement over best tabular baseline `3.3557 min`)
- **Split Conformal 90% Interval (`q_hat`):** `+/- 4.34 min` (empirical test coverage: `90.14%`)
- **Feature Attribution:** 8-step Riemann Integrated Gradients on standardized dense features surfacing signed driver delays (`top_drivers`)
- **SLA Breach PR-AUC / F1:** `0.9478` / `0.8265`
- **Calibration:** ECE reduced from `0.0325` to `0.0117` (`T = 1.2555`, `b = -0.3961`)
- **Model Cost Optimization:** Optimal `tau* = 0.17` yielding **₹23,269.91** savings per 1,000 orders (`+/- 30%` reactive cost sensitivity: `₹11,334.36` to `₹35,205.45`)
- **Automated PSI Drift Gate (`make drift`, threshold `0.2`):** **PASS** (`max_psi = 0.0039` — `distance_km: 0.0007`, `kitchen_load_30m: 0.0`, `zone_density_60m: 0.0002`, `order_value_inr: 0.0039`), with optional HTTPS/SSRF-guarded `--webhook-url` alerting
- **Shadow / Challenger Evaluation (`orderpulse shadow-eval`):** Automated champion vs. challenger test-split promotion gates (MAE, calibrated ECE, stormy/festival MAE, PR-AUC) plus non-blocking runtime shadow scoring via `SHADOW_MODEL_VERSION` exposing Prometheus `orderpulse_shadow_delay_diff_minutes` and `orderpulse_shadow_errors_total`

## 3. RAG, Agent, Live E2E & Scenario Cost Estimate
- **Policy Retrieval Recall@3:** `0.975` | **HitRate@3:** `1.000` | **MRR:** `0.900` (P95 latency `10.1 ms`, `44` atomic clauses)
- **Offline Agent Eval (120 cases + 40 injections):** Tool-Call Accuracy `100.0%` | Compliance `100.0%` | Prompt-Injection Block Rate `100.0%` (`40/40`) | Refund Leakage `₹0`
- **Live E2E Eval (`orderpulse eval --suite live`, 20 real orders + 10 injections, `DeterministicOfflineLLMClient`):** Injection Block Rate `100.0%` | Refund Leakage `₹0` | Guardrail Clamp Rate `10.00%` | Avg `14.62 ms` / P95 `29.68 ms` (see [live_eval.md](live_eval.md))
- **Curated Scenario Cost per 1,000 Cases:** **₹62,200.0** vs reactive baseline **₹133,800.0** (**`53.51%` reduction**). The held-out-month North Star requires a separate business evaluation.

## 4. Reliability, Security, Ops & Verification
- **Persistence & HITL Escalations:** WAL-mode SQLite ledger (`orderpulse/agent/storage.py`) with atomic idempotency, legacy JSONL one-time migration, operator-gated `GET /v1/escalations` and `POST /v1/escalations/{ticket_id}/resolve`, and Streamlit Escalation Queue + Drift/Live-E2E Health panel.
- **Serving & Containers:** Async FastAPI with SSE streaming (`/v1/agent/resolve/stream`), HMAC-signed production caller auth, non-root `Dockerfile`, API-only `docker-compose.yml`, and shared-loopback UI overlay `docker-compose.ui.yml` validated in GitHub Actions CI.
- **Quality Gates:** `ruff check` (`0` errors), `mypy --strict orderpulse/` (`50` source files, `0` issues), `pytest -q --cov=orderpulse` (**`70/70` passed, `96.70%` coverage**).

## 5. Manual / External Next Steps
1. Swap in the official Kaggle CSV (`data/raw/orders_base.csv`) and mentor-approved SOPs (`make data rag-index train eval live-eval drift`).
2. Pull a local Ollama model (`ollama pull qwen2.5:1.5b` + `MODEL_NAME=qwen2.5:1.5b .venv/bin/orderpulse eval --suite live`) or set `LLM_API_KEY` and a valid external `MODEL_NAME` in `.env` (then run `.venv/bin/orderpulse eval --suite live`).
3. Start Docker Desktop to run `docker compose -f docker-compose.yml -f docker-compose.ui.yml up --build` end-to-end.
4. Record the 5-minute walkthrough video using [demo_script.md](demo_script.md).
