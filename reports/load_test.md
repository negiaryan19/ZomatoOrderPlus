# Load Test Report (`50` Concurrent Users via `httpx + asyncio`)

| Endpoint | Requests | Concurrency | Errors | P50 Latency (ms) | P95 Latency (ms) | PRD Target |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `POST /v1/risk/score` (batch=1 CPU) | 100 | 1 | 0 | 1.41 ms | **1.75 ms** | `< 40 ms` |
| `POST /v1/risk/score` (concurrent) | 200 | 50 | 0 | 104.95 ms | **122.38 ms** | Stress burst |
| `POST /v1/agent/resolve` (concurrent) | 100 | 50 | 0 | 674.92 ms | **1060.42 ms** | `< 3500 ms` |

## Bottleneck Analysis
- **Lifespan Warmup:** `OrderPulseNet`, `FeaturePipeline`, `HybridRetriever` (FAISS + BM25), and precomputed `kitchen_note` embeddings are loaded once into `app.state.container`, eliminating per-request disk I/O or model instantiation.
- **Event Loop Non-Blocking:** CPU-bound PyTorch forward passes and FAISS/BM25 retrieval run off the event loop via `asyncio.to_thread`, while `predict_order_risk` and `get_order_timeline` run concurrently via `asyncio.gather`.
- **Policy Cache Hit Rate:** `@ttl_cache(ttl_seconds=300)` avoids redundant vector encodes on repeated policy complaint phrasing.
