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

    p_db = sub.add_parser("db", help="PostgreSQL schema migrations and SQLite import tooling.")
    db_sub = p_db.add_subparsers(dest="db_command", required=True)
    p_mig = db_sub.add_parser("migrate", help="Apply versioned PostgreSQL SQL migrations.")
    p_mig.add_argument(
        "--dest", type=str, default=None, help="PostgreSQL DSN (defaults to DATABASE_URL)."
    )
    p_mig.add_argument("--target-version", type=str, default=None)

    p_imp = db_sub.add_parser(
        "import-sqlite",
        help="Validate and transactionally import SQLite ledger/escalations into PostgreSQL.",
    )
    p_imp.add_argument(
        "--source", type=Path, required=True, help="Path to source SQLite DB (read-only)."
    )
    p_imp.add_argument(
        "--dest", type=str, default=None, help="PostgreSQL DSN (defaults to DATABASE_URL)."
    )
    p_imp.add_argument(
        "--dry-run", action="store_true", help="Validate without modifying destination."
    )

    p_outbox = sub.add_parser("outbox", help="Run the durable transactional outbox publisher.")
    p_outbox.add_argument("--once", action="store_true", help="Publish one batch and exit.")
    p_outbox.add_argument("--publisher-id", type=str, default=None)

    p_worker = sub.add_parser("worker", help="Run the durable Redis Streams background job worker.")
    p_worker.add_argument("--once", action="store_true", help="Process one poll batch and exit.")
    p_worker.add_argument("--worker-id", type=str, default=None)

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

    if args.command == "db":
        import json

        db_url = str(args.dest or cfg.database_url).strip()
        if not db_url:
            raise ValueError("PostgreSQL DSN required via --dest or DATABASE_URL env var.")
        if args.db_command == "migrate":
            from orderpulse.persistence.migrations import apply_postgres_migrations

            applied = apply_postgres_migrations(
                db_url,
                target_version=str(args.target_version) if args.target_version else None,
                connect_timeout_s=cfg.db_connect_timeout_seconds,
            )
            print(json.dumps({"applied_migrations": applied}, indent=2))
            return 0
        if args.db_command == "import-sqlite":
            from dataclasses import asdict

            from orderpulse.persistence.importer import import_sqlite_to_postgres

            result = import_sqlite_to_postgres(
                source_path=Path(args.source),
                database_url=db_url,
                dry_run=bool(args.dry_run),
                connect_timeout_s=cfg.db_connect_timeout_seconds,
            )
            print(json.dumps(asdict(result), indent=2))
            return 0 if result.verified else 1

    if args.command == "outbox":
        import json

        from orderpulse.jobs.broker import RedisStreamBroker
        from orderpulse.jobs.outbox import OutboxPublisher
        from orderpulse.persistence.postgres import PostgresLedgerRepository

        if not cfg.database_url.strip() or not cfg.redis_url.strip():
            raise ValueError("outbox publisher requires both DATABASE_URL and REDIS_URL.")
        repo = PostgresLedgerRepository(
            cfg.database_url,
            min_size=1,
            max_size=cfg.db_pool_max_size,
            connect_timeout_s=cfg.db_connect_timeout_seconds,
            statement_timeout_ms=cfg.db_statement_timeout_ms,
        )
        broker = RedisStreamBroker(
            cfg.redis_url,
            stream_name=cfg.job_stream_name,
            consumer_group=cfg.job_consumer_group,
        )
        publisher = OutboxPublisher(
            repo,
            broker,
            publisher_id=str(args.publisher_id) if args.publisher_id else None,
            batch_size=cfg.outbox_batch_size,
            lease_seconds=cfg.job_lease_seconds,
            poll_interval_seconds=cfg.outbox_poll_interval_seconds,
        )
        try:
            if args.once:
                print(json.dumps(publisher.publish_once(), indent=2))
            else:
                publisher.run_forever()
        finally:
            broker.close()
            repo.close()
        return 0

    if args.command == "worker":
        import json

        from orderpulse.jobs.broker import RedisStreamBroker
        from orderpulse.jobs.notifications import (
            DisabledNotificationAdapter,
            LocalRecordingNotificationAdapter,
        )
        from orderpulse.jobs.worker import JobWorker
        from orderpulse.persistence.postgres import PostgresLedgerRepository

        if not cfg.database_url.strip() or not cfg.redis_url.strip():
            raise ValueError("worker requires both DATABASE_URL and REDIS_URL.")
        repo = PostgresLedgerRepository(
            cfg.database_url,
            min_size=1,
            max_size=cfg.db_pool_max_size,
            connect_timeout_s=cfg.db_connect_timeout_seconds,
            statement_timeout_ms=cfg.db_statement_timeout_ms,
        )
        broker = RedisStreamBroker(
            cfg.redis_url,
            stream_name=cfg.job_stream_name,
            consumer_group=cfg.job_consumer_group,
        )
        adapter = (
            DisabledNotificationAdapter()
            if cfg.notification_adapter == "disabled"
            else LocalRecordingNotificationAdapter(
                cfg.resolve_path(cfg.artifacts_dir) / "local_notifications.jsonl"
            )
        )
        worker = JobWorker(
            repo,
            broker,
            adapter,
            worker_id=str(args.worker_id) if args.worker_id else None,
            lease_seconds=cfg.job_lease_seconds,
            execution_timeout_seconds=cfg.job_execution_timeout_seconds,
        )
        try:
            if args.once:
                recovered = worker.recover_and_dispatch_due()
                processed = worker.run_once(block_ms=200, count=10)
                print(json.dumps({"recovered": recovered, "processed": processed}, indent=2))
            else:
                worker.run_forever()
        finally:
            worker.close()
            broker.close()
            repo.close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
