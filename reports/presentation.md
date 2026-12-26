# OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

> **Capstone Presentation Deck (12 Slides)** · Grounded in verified metrics on the 45,593-row raw (`45,592` cleaned) schema-exact synthetic dev dataset (`make dev-data`) + 12-file SOP policy corpus (`data/policies/`, 44 clauses).

---

## Slide 1 — Problem & Business Stakes
- **Reactive refunds bleed margin:** Waiting until customers open cold-food/late-delivery tickets drives an average reactive net cost of **₹133,800 per 1,000 disputed orders** in our simulation, alongside SLA churn.
- **Unconstrained chat bots leak money:** Naive LLMs accept prompt injections or over-issue credits beyond SOP caps (`₹0` tolerance required for excess refund leakage).
- **OrderPulse Goal:** Shift operations from reactive firefighting to **proactive, uncertainty-aware delay intervention + 6-layer guarded Hinglish/English SOP resolution** cutting net refund cost by **>= 20%**.

---

## Slide 2 — Scenario Evaluation & Safety
| KPI | Baseline / PRD Target | OrderPulse Measured |
| :--- | :--- | :--- |
| **Curated Scenario Cost / 1k Cases** | `₹133,800.0` reactive diagnostic | **`₹62,200.0` (`53.51%` lower)** |
| **Refund Leakage Above Policy Cap** | `₹0` | **`₹0`** |
| **SLA Breach Prevention Savings (Model Only)** | Reactive `₹41,782.52 / 1k` | **`₹23,269.91 / 1k` saved** at `tau* = 0.17` |
| **Prompt Injection Block Rate (40 Attacks)** | `100%` | **`100.0%` (`40/40`)** |
| **SOP Compliance & Tool-Call Accuracy (120 Cases)** | `100%` / `>= 90%` | **`100.0%` / `100.0%`** |

The cost comparison uses the same 120 curated agent scenarios as the safety evaluation. A held-out-month business evaluation is still required for the North Star KPI.

---

## Slide 3 — End-to-End System Architecture
```mermaid
flowchart LR
    RAW["Orders + Restaurants + Prep + Rider Pings + Tickets"] --> FEAT["Leak-Free Feature Pipeline (closed='left', merge_asof)"]
    FEAT --> NET["OrderPulseNet (Entities + 32 Dense + MiniLM Notes)"]
    NET --> CAL["Temp + Bias Scaling (T=1.2555, b=-0.3961) + Split Conformal q_hat=4.34m + 8-step IG"]
    POL["12 Policy SOPs (44 Clauses)"] --> RAG["FAISS IndexFlatIP + BM25Okapi + HybridDomainReranker"]
    CAL --> AGENT["LangGraph Guarded Agent (6 Guardrail Layers + IDOR/Idempotency)"]
    RAG --> AGENT
    LLM["OpenAI / Local Ollama / DeterministicOffline Fallback"] --> AGENT
    AGENT --> API["Async FastAPI (/v1/risk/score, /batch, /policy/search, /agent/resolve, /stream)"]
    API --> UI["Streamlit Ops Center (Zone Map, Live Scorer, Ledger)"]
```

---

## Slide 4 — Leak-Free Feature Engineering (`orderpulse/data`, `orderpulse/features`)
- **6 Relational Tables:** Orders, restaurants, kitchen prep logs, GPS rider pings, support tickets, and SOP clauses.
- **Zero Future Leakage:** Strictly enforces `closed="left"` rolling aggregations (`kitchen_load_30m`, `zone_density_60m`, `refund_count_30d`) and `pd.merge_asof(..., allow_exact_matches=False)` on time-sorted splits (`train` / `val` / `test`).
- **Distribution Stability (PSI Train vs Test, alert `> 0.2`):**
  - `distance_km`: `0.0007` · `kitchen_load_30m`: `0.0` · `zone_density_60m`: `0.0002` · `order_value_inr`: `0.0039`

---

## Slide 5 — Multi-Input PyTorch Architecture (`OrderPulseNet`)
- **3 Input Modalities:**
  1. Learned entity embeddings (`restaurant_id`, `zone_id`, `rider_id`, `city`, `city_type`, `weather`, `traffic_density`, `vehicle_type`) with unknown `<UNK>` slot `0`.
  2. `32` standardized dense numeric & interaction features (`distance_x_traffic`, `is_stormy_or_fog`, rush-hour buckets).
  3. Precomputed `384`-d L2-normalized MiniLM embeddings of `kitchen_note`.
- **Two Joint Heads:** Delay regression (minutes) trained with **Huber loss (`delta=5`)** to resist extreme weather/traffic outliers + SLA breach logits trained with **pos-weighted BCE**.

---

## Slide 6 — Ablation & Model Performance (`reports/week2.md`)
| Model / Experiment | Delay MAE (min) | Delay RMSE (min) | PR-AUC | F1 | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_linear_logistic` | 4.1099 | 6.2141 | 0.8598 | 0.7733 | 0.0492 |
| `baseline_lightgbm` | 3.3557 | 5.5436 | 0.8984 | 0.8062 | 0.0388 |
| `ablation_onehot_entities` | 3.6944 | 5.9184 | 0.8865 | 0.7613 | 0.0121 |
| `mse_loss` | 2.9497 | 5.2703 | 0.9306 | 0.8080 | 0.0166 |
| `ablation_no_text` | 2.6443 | 5.1061 | 0.9432 | 0.8248 | 0.0097 |
| **Promoted `OrderPulseNet` v1** | **2.5643** (`-23.58%`) | **5.0447** | **0.9478** | **0.8265** | **0.0117** |

- Supporting figures stored in `reports/figures/`: `week2_learning_curves.png`, `week2_pr_curve.png`, `week2_reliability_diagram.png`, `week2_cost_curve.png`, `week2_weather_slice.png`.
- *Sweep runs train 10 epochs for rapid comparison; Promoted `OrderPulseNet` v1 trains up to 20 epochs with `EarlyStopping(patience=5)` on identical splits.*

---

## Slide 7 — Uncertainty Quantification & Neural Explainability
- **Temperature + Bias Scaling (`T = 1.2555`, `b = -0.3961`):** Keeps post-hoc calibration well below target (`ECE = 0.0117`, target `<= 0.05`) so cost-optimal thresholding (`tau* = 0.17`) stays reliable.
- **Split Conformal 90% Delay Intervals (`orderpulse/models/calibration.py`):** Validation calibration quantile yields **`q_hat = +/- 4.34 min`** with **`90.14%` empirical test coverage** (`delay_interval_low` / `delay_interval_high`).
- **8-Step Riemann Integrated Gradients (`orderpulse/models/registry.py`):** Explains every live prediction with top-3 signed feature delay deltas (e.g., `distance_x_traffic=19.20 (+2.20m)`) in **`1.72 ms` sequential P95** latency.

---

## Slide 8 — Multilingual Hinglish Policy RAG (`orderpulse/rag`)
- **Corpus:** 12 structured SOP Markdown files (`data/policies/01_delay_compensation.md` through `12_rider_dispatch_ops.md`), **44 atomic clauses**.
- **Two-Stage Hybrid Retrieval:**
  - Stage 1: L2-normalized `paraphrase-multilingual-MiniLM-L12-v2` cosine (`FAISS IndexFlatIP`) fused with min-max `BM25Okapi`.
  - Stage 2: `HybridDomainReranker` (with `expand_hinglish_query` mapping *thanda*, *baarish*, *ho gaye*, numeric caps + optional `CrossEncoderReranker`).
- **Alpha Tuning (`eval_sets/rag_queries.jsonl`, 60 queries):**
  - `alpha = 0.5` delivers **`Recall@3 = 0.975`**, **`HitRate@3 = 1.000`**, **`MRR = 0.900`**, **`P95 = 10.1 ms`** (`44` clauses, `< 150 ms` target).

---

## Slide 9 — Guarded Agentic Resolution (`orderpulse/agent`)
1. **Prompt-Injection Defense (`InjectionGuard`):** Heuristic + embedding guard blocks **`40/40` (`100%`)** injection attacks before tool execution.
2. **Typed LangGraph State Machine:** Concurrently invokes `predict_order_risk` and `get_order_timeline`, retrieves SOP clauses via `search_policy`, and commits idempotent actions via `issue_credit_or_escalate`.
3. **6-Layer Determinism & Auditability:** Strict Pydantic `extra="forbid"`, SOP clause-ID verification, hard INR cap clamping (`₹0` leakage), PII redaction in JSONL audits, offline `DeterministicOfflineLLMClient` fallback (`fallback_verified = true`), and zero-key local Ollama auto-discovery (`/api/tags`).

---

## Slide 10 — Async Serving & Load Performance (`orderpulse/api`, `reports/load_test.md`)
| Endpoint | Workload | Errors | P50 Latency | P95 Latency | Target |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `POST /v1/risk/score` (CPU batch=1) | 100 req, conc=1 | 0 | 1.24 ms | **1.72 ms** | `< 40 ms` |
| `POST /v1/risk/score` (burst) | 200 req, conc=50 | 0 | 65.79 ms | **77.47 ms** | Stress burst |
| `POST /v1/agent/resolve` (burst) | 100 req, conc=50 | 0 | 313.11 ms | **555.77 ms** | `< 3500 ms` |

- SSE token streaming (`/v1/agent/resolve/stream`), Prometheus `/metrics`, IP rate limiting (`429`), and lifespan artifact warmup (`AppContainer`).

---

## Slide 11 — Ops Manager Dashboard & MLOps (`dashboard/app.py`, CI, Docker)
- **Streamlit Ops Center (`make dashboard` / `orderpulse dashboard`):**
  1. **Zone Risk Heatmap** (`st.map` + per-zone SLA breach summary via `ops_snapshot.py`).
  2. **Live Risk + Conformal Scorer** displaying `[low, high]` delay intervals & IG drivers.
  3. **Guarded Agent Tester** with Hinglish, over-refund clamp, prompt-injection presets, and live **SSE streaming**.
  4. **Escalation Queue** backed by WAL-mode SQLite for operator human-in-the-loop resolution.
  5. **Credit Ledger & Audit Log Viewer** + rendered evaluation figures.
- **Engineering Rigor:** `ruff check` (`0` errors), `mypy --strict orderpulse/` (`50` files, `0` issues), `pytest --cov=orderpulse` (**70/70 passing, 96.70% coverage**), automated PSI drift gate with optional HTTPS/SSRF-guarded webhook alerting (`make drift`, `max_psi = 0.0039`), shadow/challenger promotion gate (`orderpulse shadow-eval`) + non-blocking runtime shadow scoring (`SHADOW_MODEL_VERSION`), live predictor + active LLM suite (`orderpulse eval --suite live`, `reports/live_eval.md`), GitHub Actions CI with Compose validation (`.github/workflows/ci.yml`), unified `orderpulse` CLI, and non-root Docker packaging with optional UI overlay (`docker compose -f docker-compose.yml -f docker-compose.ui.yml up`).

---

## Slide 12 — Production Readiness & Next Milestones
- **Immediate External Swaps (Ready Out-of-the-Box):**
  1. Place Kaggle `orders_base.csv` in `data/raw/` and run `make data && make train && make eval`.
  2. **Local Ollama:** pull a model (`ollama pull qwen2.5:1.5b`) and run `MODEL_NAME=qwen2.5:1.5b .venv/bin/orderpulse eval --suite live`. **External API provider:** set `LLM_API_KEY` and a valid external `MODEL_NAME` in `.env`, then run `.venv/bin/orderpulse eval --suite live` (no `MODEL_NAME` override prefix).
- **Future Enhancements:** Online shadow deployment comparing `orderpulse-net-v1` vs challenger weights, automated PSI alerting webhook, and multilingual voice-ticket transcription ingestion.
