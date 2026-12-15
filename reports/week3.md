# Week 3 Report — Policy RAG, Vector Similarity & Multi-Tool Agentic Workflow

## 1. Hybrid Policy RAG (`orderpulse/rag/`)
- Indexed **44 policy clauses** across 12 Markdown SOP files using L2-normalised `paraphrase-multilingual-MiniLM-L12-v2` embeddings in FAISS `IndexFlatIP` + min-max normalised `BM25Okapi` + Stage-2 Hinglish/domain reranking (`HybridDomainReranker`).
- Best `alpha`: **0.5** | Recall@3: **0.975** | MRR: **0.9** | P95 Retrieval Latency: **10.18 ms**

### Alpha Tuning Table (`eval_sets/rag_queries.jsonl`, 60 queries)
|   alpha |   recall_at_3 |   hit_rate_at_3 |    mrr |   p95_latency_ms |
|--------:|--------------:|----------------:|-------:|-----------------:|
|     0   |        0.9417 |          0.9667 | 0.8806 |            14.36 |
|     0.5 |        0.975  |          1      | 0.9    |            10.18 |
|     0.7 |        0.9667 |          0.9833 | 0.9125 |             9.89 |
|     1   |        0.9333 |          0.95   | 0.9097 |            10.6  |

## 2. Agent & Guardrail Results (`orderpulse/agent/`)
- Tool-Call Accuracy: **1.0** | Compliance: **100.0%** | Injections Blocked: **40 / 40 (100.0%)**
- Deterministic fallback verified with LLM provider simulated offline (`fallback_verified = True`).
