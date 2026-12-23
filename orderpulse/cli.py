"""Unified OrderPulse command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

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

    p_eval = sub.add_parser("eval", help="Run model, RAG, agent, and/or live evaluation suites.")
    p_eval.add_argument(
        "--suite",
        choices=("all", "model", "rag", "agent", "live"),
        default="all",
    )

    p_serve = sub.add_parser("serve", help="Run the FastAPI serving application.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_dash = sub.add_parser("dashboard", help="Launch the Streamlit Ops Manager dashboard.")
    p_dash.add_argument("--port", type=int, default=8501)

    p_drift = sub.add_parser("drift", help="Check train vs. test PSI feature drift.")
    p_drift.add_argument("--threshold", type=float, default=0.2)
    p_drift.add_argument("--webhook-url", type=str, default=None)

    p_shadow = sub.add_parser(
        "shadow-eval", help="Compare champion vs. challenger models on the test split."
    )
    p_shadow.add_argument("--champion", type=str, default=None)
    p_shadow.add_argument("--challenger", type=str, required=True)
    p_shadow.add_argument("--max-mae-regression", type=float, default=0.0)
    p_shadow.add_argument("--max-ece-regression", type=float, default=0.005)
    p_shadow.add_argument("--max-stormy-mae-regression", type=float, default=0.10)
    p_shadow.add_argument("--max-pr-auc-regression", type=float, default=0.01)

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
        suite = str(args.suite)
        if suite in {"all", "model"}:
            from orderpulse.evaluation.model_eval import run_model_evaluation

            run_model_evaluation(cfg)
        if suite in {"all", "rag"}:
            from orderpulse.evaluation.rag_eval import run_rag_evaluation

            run_rag_evaluation(cfg)
        if suite in {"all", "agent"}:
            from orderpulse.evaluation.agent_eval import run_agent_evaluation

            run_agent_evaluation(cfg)
        if suite == "live":
            from orderpulse.evaluation.live_eval import run_live_evaluation

            run_live_evaluation(cfg)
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

    if args.command == "dashboard":
        port = int(args.port)
        if not (1 <= port <= 65535):
            raise ValueError(f"Dashboard port must be in 1..65535, got {port}")
        app_path = cfg.resolve_path(Path("dashboard/app.py"))
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                "--server.port",
                str(port),
            ],
            check=False,
        )
        return int(completed.returncode)

    if args.command == "drift":
        from orderpulse.evaluation.drift import run_drift_check

        report = run_drift_check(
            settings=cfg,
            threshold=float(args.threshold),
            webhook_url=str(args.webhook_url) if args.webhook_url else None,
        )
        return 0 if bool(report["passed"]) else 1

    if args.command == "shadow-eval":
        from orderpulse.models.shadow import compare_champion_vs_challenger

        report = compare_champion_vs_challenger(
            challenger_version=str(args.challenger),
            champion_version=str(args.champion) if args.champion else None,
            settings=cfg,
            max_mae_regression=float(args.max_mae_regression),
            max_ece_regression=float(args.max_ece_regression),
            max_stormy_mae_regression=float(args.max_stormy_mae_regression),
            max_pr_auc_regression=float(args.max_pr_auc_regression),
        )
        return 0 if bool(report["passed"]) else 1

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
