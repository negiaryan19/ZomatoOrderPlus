# Week 3 Report — Policy RAG, Vector Similarity & Multi-Tool Agentic Workflow

## 1. Hybrid Policy RAG (`orderpulse/rag/`)
- Indexed **44 policy clauses** across 12 Markdown SOP files using L2-normalised `paraphrase-multilingual-MiniLM-L12-v2` embeddings in FAISS `IndexFlatIP` + min-max normalised `BM25Okapi`.
- Best `alpha`: **0.7** | Recall@3: **0.85** | MRR: **0.7847** | P95 Retrieval Latency: **9.66 ms**

### Alpha Tuning Table (`eval_sets/rag_queries.jsonl`, 60 queries)
|   alpha |   recall_at_3 |   hit_rate_at_3 |    mrr |   p95_latency_ms |
|--------:|--------------:|----------------:|-------:|-----------------:|
|     0   |        0.8083 |          0.8333 | 0.765  |            11.5  |
|     0.5 |        0.8417 |          0.8667 | 0.7692 |             9.65 |
|     0.7 |        0.85   |          0.9    | 0.7847 |             9.66 |
|     1   |        0.8167 |          0.85   | 0.7756 |            68.76 |

## 2. Agent & Guardrail Results (`orderpulse/agent/`)
- Tool-Call Accuracy: **1.0** | Compliance: **100.0%** | Injections Blocked: **40 / 40 (100.0%)**
- Deterministic fallback verified with LLM provider simulated offline (`fallback_verified = True`).
