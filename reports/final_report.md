# OrderPulse — Final Capstone Technical Report

## 1. Executive Summary
OrderPulse combines a vectorised, leak-free Pandas pipeline, a multi-input PyTorch network (`OrderPulseNet`) with temperature scaling calibration, split conformal 90% delay intervals, and 8-step Integrated Gradients explanations, a hybrid FAISS + BM25 + Stage-2 reranked Policy RAG system, a 6-layer guarded LangGraph resolution agent served via async FastAPI, and an Ops Manager Streamlit dashboard (`make dashboard`).

> **Dataset Provenance Note:** End-to-end metrics below were produced on `orders_base.csv` (SHA-256 `d293b6fc7157aef3`, `45,593` raw / `40,353` cleaned rows, `2022-02-11` to `2022-04-06`) plus the 12-file SOP corpus (`data/policies/`). Supporting tables (`restaurants`, `prep_logs`, `rider_pings`, `support_tickets`), `customer_id`, `order_value_inr`, `kitchen_note`, PRD `promised_eta_min`, and cost matrix (`₹95 / ₹35 / ₹12`) are deterministic/seeded simulations — not observed Zomato production telemetry.

## 2. Model Performance (`OrderPulseNet`)
- **Delay Regression MAE / RMSE:** 4.0491 min / 5.1651 min (`-13.58%` improvement over best tabular baseline `3.5651 min`)
- **Split Conformal 90% Interval (`q_hat`):** +/- 8.10 min (empirical test coverage: 89.35%)
- **Feature Attribution:** 8-step Riemann Integrated Gradients on standardized dense features surfacing signed driver delays (`top_drivers`)
- **SLA Breach PR-AUC / Precision / Recall / F1:** 0.4956 / 0.3038 / 0.6575 / 0.4156
- **Calibration:** ECE reduced from `0.0399` to `0.0024`
- **Model Cost Optimization:** Optimal `tau* = 0.13` yielding **₹235.61** savings per 1,000 orders (`+/- 30%` reactive cost sensitivity: ₹29.0 to ₹442.23)
- **PSI Feature Drift (Train vs Test):** `{"distance_km": 0.0269, "kitchen_load_30m": 0.0, "zone_density_60m": 0.0061, "order_value_inr": 0.0013}`

## 3. RAG, Agent & Scenario Cost Estimate
- **Policy Retrieval Recall@3:** 0.975 | **MRR:** 0.9 (P95 latency `52.9 ms`)
- **Agent Tool-Call Accuracy:** 1.0 | **Compliance:** 100.0% | **Prompt-Injection Block Rate:** 100.0% (40/40) | **Refund Leakage:** ₹0
- **Curated Scenario Cost per 1,000 Cases:** **₹62200.0** vs reactive baseline **₹133800.0** (**53.51% reduction**). See `reports/business_cost_evaluation.md` for untouched held-out test KPIs.

## 4. Limitations & Next Steps
1. See `reports/phase1_real_data_evaluation.md` for honest real-data target-vs-achieved analysis and PRD promise-offset sensitivity.
2. Configure a production LLM key or pulled Ollama model in `.env` (`OpenAICompatibleLLMClient` is already wired).
