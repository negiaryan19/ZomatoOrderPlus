"""Unified OrderPulse command-line interface."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create and configure the ``orderpulse`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="orderpulse",
        description="OrderPulse delivery risk intelligence and resolution CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("dev-data", help="Generate synthetic schema-exact orders CSV.")
    p_seed.add_argument("--rows", type=int, default=45_593)
    p_seed.add_argument("--seed", type=int, default=None)
    p_seed.add_argument("--force", action="store_true")

    sub.add_parser("data", help="Build cleaned, enriched, and feature-engineered Parquet tables.")

    p_train = sub.add_parser("train", help="Train OrderPulseNet and promote model artifact.")
    p_train.add_argument("--model-version", type=str, default=None)

    sub.add_parser("index", help="Build hybrid FAISS + BM25 policy RAG index.")

    p_eval = sub.add_parser("eval", help="Run model, RAG, and/or agent evaluation suites.")
    p_eval.add_argument(
        "--suite",
        choices=("all", "model", "rag", "agent"),
        default="all",
    )

    p_serve = sub.add_parser("serve", help="Run the FastAPI serving application.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_load = sub.add_parser("load-test", help="Benchmark live OrderPulse API throughput.")
    p_load.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_load.add_argument("--risk-requests", type=int, default=300)
    p_load.add_argument("--agent-requests", type=int, default=50)
    p_load.add_argument("--concurrency", type=int, default=20)

    return parser


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    """Parse CLI arguments and dispatch to the matching OrderPulse entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    if args.command == "dev-data":
        from orderpulse.data.dev_seed import generate_dev_orders_csv

        seed = cfg.random_seed if args.seed is None else int(args.seed)
        generate_dev_orders_csv(
            cfg.resolve_path(cfg.raw_orders_path),
            n_rows=int(args.rows),
            seed=seed,
            overwrite=bool(args.force),
        )
        return 0

    if args.command == "data":
        from orderpulse.features.pipeline import run_data_pipeline

        run_data_pipeline(cfg)
        return 0

    if args.command == "train":
        from orderpulse.models.trainer import run_training_pipeline

        train_cfg = (
            cfg.model_copy(update={"model_version": str(args.model_version)})
            if args.model_version
            else cfg
        )
        run_training_pipeline(train_cfg)
        return 0

    if args.command == "index":
        from orderpulse.rag.index import main as index_main

        index_main(cfg)
        return 0

    if args.command == "eval":
        from orderpulse.evaluation.agent_eval import run_agent_evaluation
        from orderpulse.evaluation.model_eval import run_model_evaluation
        from orderpulse.evaluation.rag_eval import run_rag_evaluation

        suite = str(args.suite)
        if suite in {"all", "model"}:
            run_model_evaluation(cfg)
        if suite in {"all", "rag"}:
            run_rag_evaluation(cfg)
        if suite in {"all", "agent"}:
            run_agent_evaluation(cfg)
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "orderpulse.api.main:app",
            host=str(args.host),
            port=int(args.port),
            log_level=cfg.log_level.lower(),
        )
        return 0

    if args.command == "load-test":
        from orderpulse.evaluation.load_test import run_load_test

        asyncio.run(
            run_load_test(
                base_url=str(args.base_url),
                n_risk_requests=int(args.risk_requests),
                n_agent_requests=int(args.agent_requests),
                concurrency=int(args.concurrency),
                settings=cfg,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
