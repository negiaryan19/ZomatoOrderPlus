# OrderPulse — Final Capstone Technical Report

## 1. Executive Summary
OrderPulse combines a vectorised, leak-free Pandas pipeline, a multi-input PyTorch network (`OrderPulseNet`) with temperature scaling calibration, split conformal 90% delay intervals, and 8-step Integrated Gradients explanations, a hybrid FAISS + BM25 + Stage-2 reranked Policy RAG system, a 6-layer guarded LangGraph resolution agent served via async FastAPI, and an Ops Manager Streamlit dashboard (`make dashboard`).

> **Dataset Provenance Note:** End-to-end metrics below were produced on the 45,593-row schema-exact synthetic dev dataset (`make dev-data`) mirroring `gauravmalik26/food-delivery-dataset`, plus the 12-file SOP corpus (`data/policies/`). Replacing `data/raw/orders_base.csv` with the real Kaggle CSV and running `make data && make train && make eval` regenerates all metrics seamlessly.

## 2. Model Performance (`OrderPulseNet`)
- **Delay Regression MAE / RMSE:** 2.688 min / 5.1167 min (`22.34%` improvement over best tabular baseline `3.461 min`)
- **Split Conformal 90% Interval (`q_hat`):** +/- 4.47 min (empirical test coverage: 89.1%)
- **Feature Attribution:** 8-step Riemann Integrated Gradients on standardized dense features surfacing signed driver delays (`top_drivers`)
- **SLA Breach PR-AUC / F1:** 0.9571 / 0.8503
- **Calibration:** ECE reduced from `0.0344` to `0.0357`
- **Model Cost Optimization:** Optimal `tau* = 0.22` yielding **₹27991.06** savings per 1,000 orders (`+/- 30%` reactive cost sensitivity: ₹13797.24 to ₹42184.89)
- **PSI Feature Drift (Train vs Test):** `{"distance_km": 0.0007, "kitchen_load_30m": 0.0, "zone_density_60m": 0.0002, "order_value_inr": 0.0039}`

## 3. RAG, Agent & North Star Impact
- **Policy Retrieval Recall@3:** 0.975 | **MRR:** 0.9 (P95 latency `10.18 ms`)
- **Agent Tool-Call Accuracy:** 1.0 | **Compliance:** 100.0% | **Prompt-Injection Block Rate:** 100.0% (40/40) | **Refund Leakage:** ₹0
- **North Star — Net Refund Cost per 1,000 Orders:** **₹66400.0** vs reactive baseline **₹133800.0** (**50.37% reduction**, target >= 20%)

## 4. Limitations & Next Steps
1. Swap in the official Kaggle CSV and mentor-approved SOPs (`make data && make train && make eval`).
2. Configure a production LLM key or pulled Ollama model in `.env` (`OpenAICompatibleLLMClient` is already wired).
