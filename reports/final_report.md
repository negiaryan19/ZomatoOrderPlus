# OrderPulse — Final Capstone Technical Report

## 1. Executive Summary
OrderPulse combines a vectorised, leak-free Pandas pipeline, a multi-input PyTorch network (`OrderPulseNet`) with temperature scaling calibration, split conformal 90% delay intervals, and 8-step Integrated Gradients explanations, a hybrid FAISS + BM25 + Stage-2 reranked Policy RAG system, a 6-layer guarded LangGraph resolution agent served via async FastAPI, and an Ops Manager Streamlit dashboard (`make dashboard`).

> **Dataset Provenance Note:** End-to-end metrics below were produced on the 45,593-row raw (`45,592` cleaned) schema-exact synthetic dev dataset (`make dev-data`) mirroring `gauravmalik26/food-delivery-dataset`, plus the 12-file SOP corpus (`data/policies/`). Replacing `data/raw/orders_base.csv` with the real Kaggle CSV and running `make data && make train && make eval` regenerates all metrics seamlessly.

## 2. Model Performance (`OrderPulseNet`)
- **Delay Regression MAE / RMSE:** 2.5643 min / 5.0447 min (`23.58%` improvement over best tabular baseline `3.3557 min`)
- **Split Conformal 90% Interval (`q_hat`):** +/- 4.34 min (empirical test coverage: 90.14%)
- **Feature Attribution:** 8-step Riemann Integrated Gradients on standardized dense features surfacing signed driver delays (`top_drivers`)
- **SLA Breach PR-AUC / F1:** 0.9478 / 0.8265
- **Calibration:** ECE reduced from `0.0325` to `0.0117`
- **Model Cost Optimization:** Optimal `tau* = 0.17` yielding **₹23269.91** savings per 1,000 orders (`+/- 30%` reactive cost sensitivity: ₹11334.36 to ₹35205.45)
- **PSI Feature Drift (Train vs Test):** `{"distance_km": 0.0007, "kitchen_load_30m": 0.0, "zone_density_60m": 0.0002, "order_value_inr": 0.0039}`

## 3. RAG, Agent & North Star Impact
- **Policy Retrieval Recall@3:** 0.975 | **MRR:** 0.9 (P95 latency `10.1 ms`)
- **Agent Tool-Call Accuracy:** 1.0 | **Compliance:** 100.0% | **Prompt-Injection Block Rate:** 100.0% (40/40) | **Refund Leakage:** ₹0
- **North Star — Net Refund Cost per 1,000 Orders:** **₹66400.0** vs reactive baseline **₹133800.0** (**50.37% reduction**, target >= 20%)

## 4. Limitations & Next Steps
1. Swap in the official Kaggle CSV and mentor-approved SOPs (`make data && make train && make eval`).
2. Configure a production LLM key or pulled Ollama model in `.env` (`OpenAICompatibleLLMClient` is already wired).
