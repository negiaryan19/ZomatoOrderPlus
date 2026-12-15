# OrderPulse — Delivery Risk Intelligence & Autonomous Order-Resolution Agent

> **Capstone Presentation Deck (12 Slides)** · Grounded in verified metrics on the 45,593-row schema-exact synthetic dev dataset (`make dev-data`) + 12-file SOP policy corpus (`data/policies/`, 44 clauses).

---

## Slide 1 — Problem & Business Stakes
- **Reactive refunds bleed margin:** Waiting until customers open cold-food/late-delivery tickets drives an average reactive net cost of **₹133,800 per 1,000 disputed orders** in our simulation, alongside SLA churn.
- **Unconstrained chat bots leak money:** Naive LLMs accept prompt injections or over-issue credits beyond SOP caps (`₹0` tolerance required for excess refund leakage).
- **OrderPulse Goal:** Shift operations from reactive firefighting to **proactive, uncertainty-aware delay intervention + 6-layer guarded Hinglish/English SOP resolution** cutting net refund cost by **>= 20%**.

---

## Slide 2 — North Star Business Impact
| KPI | Baseline / PRD Target | OrderPulse Measured |
| :--- | :--- | :--- |
| **North Star Net Refund Cost / 1k Orders** | `₹133,800.0` reactive (`>= 20%` cut) | **`₹66,400.0` (`-50.37%`)** |
| **Refund Leakage Above Policy Cap** | `₹0` | **`₹0`** |
| **SLA Breach Prevention Savings (Model Only)** | Reactive `₹49,010.51 / 1k` | **`₹27,991.06 / 1k` saved** at `tau* = 0.22` |
| **Prompt Injection Block Rate (40 Attacks)** | `100%` | **`100.0%` (`40/40`)** |
| **SOP Compliance & Tool-Call Accuracy (120 Cases)** | `100%` / `>= 90%` | **`100.0%` / `100.0%`** |

---

## Slide 3 — End-to-End System Architecture
```mermaid
flowchart LR
    RAW["Orders + Restaurants + Prep + Rider Pings + Tickets"] --> FEAT["Leak-Free Feature Pipeline (closed='left', merge_asof)"]
    FEAT --> NET["OrderPulseNet (Entities + 32 Dense + MiniLM Notes)"]
    NET --> CAL["Temp Scaling T=1.2788 + Split Conformal q_hat=4.47m + 8-step IG"]
    POL["12 Policy SOPs (44 Clauses)"] --> RAG["FAISS IndexFlatIP + BM25Okapi + HybridDomainReranker"]
    CAL --> AGENT["LangGraph Guarded Agent (6 Guardrail Layers)"]
    RAG --> AGENT
    LLM["OpenAI / Local Ollama / DeterministicOffline Fallback"] --> AGENT
    AGENT --> API["Async FastAPI (/v1/risk/score, /v1/agent/resolve, /stream, /metrics)"]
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
| `baseline_linear_logistic` | 4.2514 | 6.3350 | 0.8845 | 0.7962 | 0.0447 |
| `baseline_lightgbm` | 3.4610 | 5.6667 | 0.9163 | 0.8229 | 0.0250 |
| `ablation_onehot_entities` | 3.7384 | 5.9528 | 0.9095 | 0.7723 | 0.0512 |
| `mse_loss` | 3.1042 | 5.3942 | 0.9408 | 0.8245 | 0.0418 |
| `ablation_no_text` | 2.7959 | 5.1969 | 0.9523 | 0.8397 | 0.0448 |
| **Promoted `OrderPulseNet` v1** | **2.6880** (`-22.34%`) | **5.1167** | **0.9571** | **0.8503** | **0.0357** |

- Supporting figures stored in `reports/figures/`: `week2_learning_curves.png`, `week2_pr_curve.png`, `week2_reliability_diagram.png`, `week2_cost_curve.png`, `week2_weather_slice.png`.

---

## Slide 7 — Uncertainty Quantification & Neural Explainability
- **Temperature Scaling (`T = 1.2788`):** Keeps post-hoc calibration well below target (`ECE = 0.0357`, target `<= 0.05`) so cost-optimal thresholding (`tau* = 0.22`) stays reliable.
- **Split Conformal 90% Delay Intervals (`orderpulse/models/calibration.py`):** Validation calibration quantile yields **`q_hat = +/- 4.47 min`** with **`89.1%` empirical test coverage** (`delay_interval_low` / `delay_interval_high`).
- **8-Step Riemann Integrated Gradients (`orderpulse/models/registry.py`):** Explains every live prediction with signed feature delay deltas (e.g., `distance_x_traffic=19.20 (+2.20m)`) in **`1.75 ms` sequential P95** latency.

---

## Slide 8 — Multilingual Hinglish Policy RAG (`orderpulse/rag`)
- **Corpus:** 12 structured SOP Markdown files (`data/policies/01_delay_compensation.md` through `12_rider_dispatch_ops.md`), **44 atomic clauses**.
- **Two-Stage Hybrid Retrieval:**
  - Stage 1: L2-normalized `paraphrase-multilingual-MiniLM-L12-v2` cosine (`FAISS IndexFlatIP`) fused with min-max `BM25Okapi`.
  - Stage 2: `HybridDomainReranker` (with `expand_hinglish_query` mapping *thanda*, *baarish*, *ho gaye*, numeric caps + optional `CrossEncoderReranker`).
- **Alpha Tuning (`eval_sets/rag_queries.jsonl`, 60 queries):**
  - `alpha = 0.5` delivers **`Recall@3 = 0.975`**, **`HitRate@3 = 1.000`**, **`MRR = 0.900`**, **`P95 = 10.18 ms`** (`44` clauses, `< 150 ms` target).

---

## Slide 9 — Guarded Agentic Resolution (`orderpulse/agent`)
1. **Prompt-Injection Defense (`InjectionGuard`):** Heuristic + embedding guard blocks **`40/40` (`100%`)** injection attacks before tool execution.
2. **Typed LangGraph State Machine:** Concurrently invokes `predict_order_risk` and `get_order_timeline`, retrieves SOP clauses via `search_policy`, and commits idempotent actions via `issue_credit_or_escalate`.
3. **6-Layer Determinism & Auditability:** Strict Pydantic `extra="forbid"`, SOP clause-ID verification, hard INR cap clamping (`₹0` leakage), PII redaction in JSONL audits, offline `DeterministicOfflineLLMClient` fallback (`fallback_verified = true`), and zero-key local Ollama auto-discovery (`/api/tags`).

---

## Slide 10 — Async Serving & Load Performance (`orderpulse/api`, `reports/load_test.md`)
| Endpoint | Workload | Errors | P50 Latency | P95 Latency | Target |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `POST /v1/risk/score` (CPU batch=1) | 100 req, conc=1 | 0 | 1.41 ms | **1.75 ms** | `< 40 ms` |
| `POST /v1/risk/score` (burst) | 200 req, conc=50 | 0 | 104.95 ms | **122.38 ms** | Stress burst |
| `POST /v1/agent/resolve` (burst) | 100 req, conc=50 | 0 | 674.92 ms | **1060.42 ms** | `< 3500 ms` |

- SSE token streaming (`/v1/agent/resolve/stream`), Prometheus `/metrics`, IP rate limiting (`429`), and lifespan artifact warmup (`AppContainer`).

---

## Slide 11 — Ops Manager Dashboard & MLOps (`dashboard/app.py`, CI, Docker)
- **Streamlit Ops Center (`make dashboard`):**
  1. **Zone Risk Heatmap** (`st.map` + per-zone SLA breach summary via `ops_snapshot.py`).
  2. **Live Risk + Conformal Scorer** displaying `[low, high]` delay intervals & IG drivers.
  3. **Guarded Agent Tester** with Hinglish, over-refund clamp, and prompt-injection presets.
  4. **Credit Ledger & Audit Log Viewer** + rendered evaluation figures.
- **Engineering Rigor:** `ruff check` (`0` errors), `mypy --strict orderpulse/` (`45` files, `0` issues), `pytest --cov=orderpulse` (**34/34 passing, 82.35% coverage**), GitHub Actions CI (`.github/workflows/ci.yml`), and multi-layer Docker containerization (`Dockerfile`, `docker-compose.yml`).

---

## Slide 12 — Production Readiness & Next Milestones
- **Immediate External Swaps (Ready Out-of-the-Box):**
  1. Place Kaggle `orders_base.csv` in `data/raw/` and run `make data && make train && make eval`.
  2. Pull a local Ollama model (`ollama pull llama3.1:8b` or `qwen2.5:0.5b`) or set `LLM_API_KEY` in `.env` — `create_app_container` auto-selects it without code edits.
- **Future Enhancements:** Online shadow deployment comparing `orderpulse-net-v1` vs challenger weights, automated PSI alerting webhook, and multilingual voice-ticket transcription ingestion.
