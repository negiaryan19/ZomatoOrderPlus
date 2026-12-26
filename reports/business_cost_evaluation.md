# Held-Out Business Cost Evaluation Report

> [!IMPORTANT]
> **Simulation Disclosure:** Customer support tickets, wallet credits, CSAT assumptions, and the PRD cost matrix (`₹95` reactive breach / `₹35` proactive breach / `₹12` false alarm) are **simulated assumptions** applied to the untouched chronological held-out test split of `data/raw/orders_base.csv`. **These figures are NOT observed Zomato production savings.**

## 1. Evaluation Scope & Provenance
- **Model Version:** `v2` (`val`-selected threshold `tau* = 0.13`)
- **Raw Dataset SHA-256:** `d293b6fc7157aef30fb34301216a3432ec895d407ce2ea9edddf942b416cdde1`
- **Held-Out Test Split:** `2022-03-31` to `2022-04-06` (**6,621** orders, **73** PRD breaches = **1.103%**)
- **Simulated Ticket Pool (test split, seed 42):** **359** synthetic tickets (never used to train or tune thresholds)

## 2. Primary Cost KPI Summary (`₹95 / ₹35 / ₹12`)

| Metric | Target | Measured (Simulated) | Status |
| :--- | :--- | :--- | :--- |
| Reactive Baseline Cost / 1,000 Orders | Baseline | **₹1,047.42** | — |
| OrderPulse Cost / 1,000 Orders | Lower is better | **₹811.81** | — |
| Estimated Cost Reduction | `>= 20.0%` | **22.49%** (`₹235.61` / 1k) | MET |
| Proactive Notification Rate (Recall on Breaches) | Diagnostic | **65.75%** (`48/73`) | — |
| False Notification Rate (FPR on On-Time Orders) | Lower is better | **1.68%** (`110/6548`) | — |
| Policy Compliance (held-out agent audit, n=30) | `100%` | **100.0%** | MET |
| Refund Leakage (INR) | `₹0` | **₹0** | MET |
| Correct Escalation Rate (High-Value > ₹2,500) | `100%` | **N/A (0 high-val)** | — |
| Duplicate Autonomous Credit Prevented | `True` | **`True`** | MET |

## 3. Reactive Cost Sensitivity (`±30%`)

| scenario     |   c_reactive_inr |   reactive_baseline_cost_per_1k_inr |   orderpulse_cost_per_1k_inr |   savings_per_1k_inr |   savings_pct |
|:-------------|-----------------:|------------------------------------:|-----------------------------:|---------------------:|--------------:|
| minus_30_pct |             66.5 |                              733.2  |                       704.2  |                29    |          3.96 |
| base         |             95   |                             1047.42 |                       811.81 |               235.61 |         22.49 |
| plus_30_pct  |            123.5 |                             1361.65 |                       919.42 |               442.23 |         32.48 |

## 4. Interpretation Note
On the real Kaggle dataset, the PRD `promised_eta_min` formula averages ~41.5 min while real `Time_taken(min)` averages ~26.3 min, producing a low `1.103%` breach rate on held-out test orders. When breaches are rare (`~1.1%`), false-alarm costs (`₹12` on ~98.9% on-time orders) quickly outweigh reactive-to-proactive savings (`₹95 - ₹35 = ₹60` on ~1.1% breaches), severely bounding achievable simulated cost reduction.
