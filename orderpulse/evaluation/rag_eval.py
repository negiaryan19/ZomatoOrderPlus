"""Hybrid Policy RAG evaluation (alpha sweep, Recall@3, MRR, and P95 retrieval latency)."""

import json
import time

import numpy as np

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.evaluation.eval_data_builder import build_eval_sets
from orderpulse.rag.retriever import HybridRetriever

_logger = get_logger("orderpulse.evaluation.rag_eval")


def run_rag_evaluation(settings: Settings | None = None) -> dict[str, object]:
    """Run ``alpha`` sweep across ``{0.0, 0.5, 0.7, 1.0}`` on ``eval_sets/rag_queries.jsonl``."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    eval_dir = cfg.resolve_path(cfg.eval_sets_dir)
    queries_path = eval_dir / "rag_queries.jsonl"
    if not queries_path.exists():
        build_eval_sets(eval_dir)

    queries = [
        json.loads(line)
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    retriever = HybridRetriever(
        index_dir=cfg.resolve_path(cfg.index_dir),
        policies_dir=cfg.resolve_path(cfg.policies_dir),
        embedding_model_name=cfg.embedding_model_name,
    )

    sweep_results: list[dict[str, float]] = []
    for alpha in (0.0, 0.5, 0.7, 1.0):
        recall_sum = 0.0
        hits_at_3 = 0
        rr_sum = 0.0
        latencies_ms: list[float] = []

        for q in queries:
            filters: dict[str, str] = {}
            if q.get("section"):
                filters["section"] = str(q["section"])
            if q.get("is_gold"):
                filters["is_gold"] = "true"

            t0 = time.perf_counter()
            results = retriever.search_sync(
                query=str(q["query"]),
                k=5,
                filters=filters or None,
                alpha=alpha,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            expected = set(q["expected_clauses"])
            top3 = [r.clause_id for r in results[:3]]
            matched = set(top3) & expected
            if expected:
                recall_sum += len(matched) / len(expected)
            if matched:
                hits_at_3 += 1

            rr = 0.0
            for rank, chunk in enumerate([r.clause_id for r in results], start=1):
                if chunk in expected:
                    rr = 1.0 / rank
                    break
            rr_sum += rr

        n = max(len(queries), 1)
        sweep_results.append(
            {
                "alpha": alpha,
                "recall_at_3": round(recall_sum / n, 4),
                "hit_rate_at_3": round(hits_at_3 / n, 4),
                "mrr": round(rr_sum / n, 4),
                "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            }
        )

    best = max(sweep_results, key=lambda r: (r["recall_at_3"], r["mrr"]))
    summary: dict[str, object] = {
        "n_queries": len(queries),
        "best_alpha": best["alpha"],
        "best_recall_at_3": best["recall_at_3"],
        "best_mrr": best["mrr"],
        "p95_latency_ms": best["p95_latency_ms"],
        "alpha_sweep": sweep_results,
    }
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "rag_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _logger.info("rag_eval_complete", **summary)
    return summary


if __name__ == "__main__":
    run_rag_evaluation()
