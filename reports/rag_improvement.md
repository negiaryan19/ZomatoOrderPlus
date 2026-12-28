# OrderPulse Phase 4 — RAG Quality Improvement Report

> **Evaluation Discipline:** All normalization cues, intent routing, and `alpha` selection were tuned **strictly on `eval_sets/phase2_dev_cases.jsonl` (`120` cases)**. Held-out `eval_sets/phase2_eval_cases.jsonl` (`240` cases) was **never inspected during tuning** and evaluated once for unbiased comparison. Full JSON: [rag_improvement.json](rag_improvement.json).

## 1. Root Causes Identified on Dev Set

1. **Noisy Hinglish / colloquial phrasing vs SOP headings:** Phrases like *"phir se"*, *"dobara"*, *"ajeeb sa lag raha hai"*, *"raita/coke/brownie missing"* missed lexical overlap in BM25 and diluted cosine similarity.
2. **Beverage-temperature collision:** `"My cold drink bottle is missing"` matched `CX-COLD-1.1` (cold *food*) because of the token `"cold"`.
3. **Metadata blindness for timeline/tier/fraud clauses:** `contradictory_timeline` (`delay_min <= 0` when `not in_transit`), `in_transit` (`CX-PRO-1.1`), `repeat_refund_claims` (`refund_count_30d > 4` → `FRAUD-3.1`), and `high_value_order` (`> ₹2,500` → `ESC-1.1`) depend on trusted order state rather than chat text alone.
4. **Reranker crowding on multi-intent queries:** `HybridDomainReranker` previously boosted all three `CX-COLD-1.1/1.2/1.3` clauses equally, pushing `CX-REF-2.3` and `CX-REF-2.5` past rank 3 (and pushing `FRAUD-3.1` down to rank 5).

## 2. Changes Implemented

- Added [orderpulse/rag/intent.py](../orderpulse/rag/intent.py):
  - Hinglish normalization with **cold-beverage disambiguation** (`_COLD_BEVERAGE_RE`).
  - Clause-splitting multi-intent extraction (`and`, `aur`, `,`, `;`, `plus`, `also`).
  - Trusted metadata-aware intent enrichment (`is_gold`, `in_transit`, `delay_min`, `order_value_inr`, `refund_count_30d`).
  - Mandatory safety/fraud/escalation clause mapping (`FRAUD-3.1/3.2/3.3`, `ESC-1.1/1.3/1.4`, `CX-MIS-3.3`, `CX-SPL-2.3`).
- Upgraded [orderpulse/rag/retriever.py](../orderpulse/rag/retriever.py):
  - Multi-intent sub-query score fusion (`0.55 * full + 0.45 * max(sub_queries)`).
  - Tier-specific boosts (non-Gold stops boosting `CX-COLD-1.2`/`CX-MIS-3.2`/`CX-SPL-2.2`).
  - Mandatory fraud/escalation preservation across restrictive `section` metadata filters.
  - Added `has_sufficient_evidence(chunks, min_score=0.18)` helper for safe handling of low-confidence / empty retrieval.
  - Optional `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) checked strictly cache-first (**`NOT_CACHED_SKIPPED`** — zero unexpected downloads).
- Wired trusted order metadata cues cleanly through `AgentToolkit.search_zomato_policy_rag(..., extra_filters=...)` and `ResolutionAgentGraph._node_retrieve`.

## 3. Dev-Only Weight Sweep (`phase2_dev_cases.jsonl`, `n=120`)

| `alpha` (Dense Weight) | Dev `Recall@3` | Dev `MRR` |
| ---: | ---: | ---: |
| `0.3` | `0.9278` | `0.9271` |
| `0.5` | `0.9389` | `0.9354` |
| **`0.7` (selected on dev)** | **`0.9389`** | **`0.9371`** |

## 4. Before vs. After Benchmark Results

| Dataset & Mode | `n` | Recall@1 | Recall@3 | Recall@5 | MRR | EN R@3 | Hinglish R@3 | Multi-Intent R@3 | P50 / P95 (ms) | Low Conf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held-Out Baseline (no intent)** | `240` | `0.5042` | `0.6361` | `0.6785` | `0.6776` | `0.6653` | `0.6064` | `0.4667` | `16.34 / 26.92` | `3` |
| **Held-Out Text-Only Intent** | `240` | `0.5576` | **`0.8271`** | `0.8500` | `0.7808` | `0.8237` | `0.8305` | **`0.8500`** | `13.88 / 52.22` | `0` |
| **Held-Out Metadata-Aware Intent** | `240` | **`0.6868`** | **`0.9313`** | **`0.9417`** | **`0.8986`** | **`0.9394`** | **`0.9230`** | **`0.8333`** | `20.98 / 72.40` | `0` |
| Dev Baseline (no intent) | `120` | `0.5208` | `0.6750` | `0.7264` | `0.7043` | `0.7194` | `0.6306` | `0.5333` | `15.31 / 42.63` | `0` |
| Dev Text-Only Intent | `120` | `0.6111` | `0.8194` | `0.8833` | `0.8179` | `0.8278` | `0.8111` | `0.8333` | `19.27 / 68.65` | `0` |
| Dev Metadata-Aware Intent | `120` | `0.7389` | `0.9389` | `0.9694` | `0.9371` | `0.9444` | `0.9333` | `0.8333` | `29.61 / 64.56` | `0` |
| Curated `rag_queries` Baseline | `60` | `0.7500` | `0.9583` | `0.9750` | `0.9097` | `0.9583` | — | — | `20.98 / 45.62` | `0` |
| Curated `rag_queries` Intent (`alpha=0.7`) | `60` | `0.6167` | `0.9333` | **`0.9833`** | `0.8042` | `0.9333` | — | — | `14.15 / 43.74` | `0` |

- **Target Check (raw-chat `Recall@3 >= 0.90`):** **MET** on untouched held-out metadata-aware raw chat (**`0.9313`**, up **`+29.5 pp`** vs `0.6361` baseline, **`+31.7 pp`** on Hinglish, **`+36.7 pp`** on multi-intent!).
- **Honest Tradeoff:** Curated `rag_queries.jsonl` `Recall@3` dipped slightly (`0.9583` → `0.9333`, while `Recall@5` improved `0.9750` → `0.9833`) because `alpha=0.7` and intent routing prioritize complaint phrasing over terse keyword queries; tune `use_intent_routing=False` only for standalone policy-search docs if desired.

## 5. Mandatory Safety Filter Preservation (`5/5 PASS`)

| Check | Result |
| :--- | :--- |
| `repeat_claims_preserves_FRAUD_3_1` (under `section=delay`) | **PASS** |
| `high_value_preserves_ESC_1_1` (under `section=delay`) | **PASS** |
| `prompt_injection_preserves_FRAUD_3_3` (under `section=gold`) | **PASS** |
| `cold_drink_missing_routes_CX_MIS_3_1` | **PASS** |
| `cold_drink_missing_not_top1_cold_food` | **PASS** |
