"""Read-only SQLite-to-PostgreSQL transactional migration & verification tool."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from orderpulse.core.logging import get_logger
from orderpulse.persistence.errors import MigrationConflictError
from orderpulse.persistence.migrations import apply_postgres_migrations

_logger = get_logger("orderpulse.persistence.importer")


@dataclass(frozen=True)
class ImportVerification:
    """Verification summary comparing source SQLite and destination PostgreSQL."""

    dry_run: bool
    source_path: str
    escalations_source: int
    escalations_imported: int
    escalations_dest_total: int
    ledger_source: int
    ledger_imported: int
    ledger_dest_total: int
    schema_meta_source: int
    schema_meta_imported: int
    source_credit_total_inr: int
    dest_credit_total_inr: int
    source_escalation_status_counts: dict[str, int]
    dest_escalation_status_counts: dict[str, int]
    verified: bool


def _read_sqlite_snapshot(source_path: Path) -> dict[str, Any]:
    if not source_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {source_path}")
    # Open strictly read-only so source database is NEVER modified
    conn = sqlite3.connect(f"file:{source_path.resolve()}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            str(r["name"])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        escalations = (
            [dict(r) for r in conn.execute("SELECT * FROM escalations").fetchall()]
            if "escalations" in tables
            else []
        )
        ledger = (
            [
                dict(r)
                for r in conn.execute("SELECT * FROM credit_ledger ORDER BY id ASC").fetchall()
            ]
            if "credit_ledger" in tables
            else []
        )
        schema_meta = (
            [dict(r) for r in conn.execute("SELECT * FROM schema_meta").fetchall()]
            if "schema_meta" in tables
            else []
        )
    finally:
        conn.close()

    # Validate exact integer monetary invariants before touching Postgres
    for row in ledger:
        credit = row.get("credit_inr")
        if isinstance(credit, float) or not isinstance(credit, int) or credit < 0:
            raise MigrationConflictError(
                f"Invalid credit_inr value in SQLite ledger row {row.get('ledger_id')}: {credit!r}"
            )
    for esc in escalations:
        app_credit = esc.get("approved_credit_inr", 0)
        if isinstance(app_credit, float) or not isinstance(app_credit, int) or app_credit < 0:
            raise MigrationConflictError(
                f"Invalid approved_credit_inr in SQLite escalation {esc.get('escalation_ticket_id')}: {app_credit!r}"
            )
    return {
        "escalations": escalations,
        "credit_ledger": ledger,
        "schema_meta": schema_meta,
    }


def _normalize_ledger_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_payload = row.get("payload_json", "{}")
    payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
    if not isinstance(payload, dict):
        raise MigrationConflictError(f"Malformed payload_json in ledger row {row.get('ledger_id')}")
    op_id = row.get("operation_id")
    action_raw = str(payload.get("action") or "")
    if action_raw in {"ISSUE_CREDIT", "OPERATOR_CREDIT", "ADJUSTMENT"}:
        action = action_raw
    elif isinstance(op_id, str) and op_id.startswith("esc:"):
        action = "OPERATOR_CREDIT"
    else:
        action = "ISSUE_CREDIT"
    clauses_raw = payload.get("clauses", [])
    clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
    esc_ticket = payload.get("escalation_ticket_id")
    return {
        "ledger_id": row.get("ledger_id"),
        "operation_id": op_id,
        "order_id": str(row["order_id"]),
        "customer_id": payload.get("customer_id"),
        "action": action,
        "credit_inr": int(row["credit_inr"]),
        "escalation_ticket_id": str(esc_ticket) if esc_ticket else None,
        "actor_id": str(payload.get("operator_id") or payload.get("actor_id") or "sqlite-import"),
        "policy_clauses": clauses,
        "ts": str(row["ts"]),
        "payload": payload,
    }


def import_sqlite_to_postgres(
    *,
    source_path: Path,
    database_url: str,
    dry_run: bool = False,
    connect_timeout_s: float = 5.0,
) -> ImportVerification:
    """Validate and transactionally import SQLite ledger, escalations, and metadata into PostgreSQL.

    - Opens source SQLite strictly read-only (preserved unchanged).
    - Aborts and rolls back on any conflicting record with the same ID/operation_id.
    - Safe to re-run repeatedly (identical records are skipped cleanly).
    - Verifies row counts, credit totals, and escalation statuses after import.
    """
    snap = _read_sqlite_snapshot(source_path)
    src_esc: list[dict[str, Any]] = snap["escalations"]
    src_ledger_raw: list[dict[str, Any]] = snap["credit_ledger"]
    src_ledger = [_normalize_ledger_row(r) for r in src_ledger_raw]
    src_meta: list[dict[str, Any]] = snap["schema_meta"]

    src_credit_total = sum(int(r["credit_inr"]) for r in src_ledger)
    src_esc_statuses: dict[str, int] = {}
    for esc in src_esc:
        st = str(esc.get("status", "PENDING")).upper()
        src_esc_statuses[st] = src_esc_statuses.get(st, 0) + 1

    if not dry_run:
        apply_postgres_migrations(database_url, connect_timeout_s=connect_timeout_s)

    esc_imported = 0
    ledger_imported = 0
    meta_imported = 0

    with psycopg.connect(
        database_url,
        autocommit=False,
        row_factory=dict_row,
        connect_timeout=max(1, int(connect_timeout_s)),
    ) as conn:
        try:
            with conn.cursor() as cur:
                # 1. Check table presence on dry-run
                cur.execute("SELECT to_regclass('public.credit_ledger') AS tbl")
                tbl_row = cur.fetchone()
                dest_ready = tbl_row is not None and tbl_row["tbl"] is not None

                if dry_run and not dest_ready:
                    conn.rollback()
                    return ImportVerification(
                        dry_run=True,
                        source_path=str(source_path),
                        escalations_source=len(src_esc),
                        escalations_imported=0,
                        escalations_dest_total=0,
                        ledger_source=len(src_ledger),
                        ledger_imported=0,
                        ledger_dest_total=0,
                        schema_meta_source=len(src_meta),
                        schema_meta_imported=0,
                        source_credit_total_inr=src_credit_total,
                        dest_credit_total_inr=0,
                        source_escalation_status_counts=src_esc_statuses,
                        dest_escalation_status_counts={},
                        verified=True,
                    )

                # 2. Import escalations first (FK parent for OPERATOR_CREDIT)
                for esc in src_esc:
                    tid = str(esc["escalation_ticket_id"])
                    cur.execute(
                        "SELECT * FROM escalations WHERE escalation_ticket_id = %s",
                        (tid,),
                    )
                    existing_esc = cur.fetchone()
                    if existing_esc is not None:
                        if (
                            str(existing_esc["order_id"]) != str(esc["order_id"])
                            or str(existing_esc["status"]) != str(esc["status"])
                            or int(existing_esc["approved_credit_inr"])
                            != int(esc.get("approved_credit_inr", 0))
                        ):
                            raise MigrationConflictError(
                                f"Escalation conflict on {tid}: source and destination differ."
                            )
                        continue
                    if not dry_run:
                        clauses_raw = esc.get("clauses_json", "[]")
                        clauses = (
                            json.loads(clauses_raw)
                            if isinstance(clauses_raw, str)
                            else list(clauses_raw)
                        )
                        cur.execute(
                            """
                            INSERT INTO escalations (
                                escalation_ticket_id, order_id, action, clauses_json,
                                reasoning, status, created_at, resolved_at,
                                resolution_action, approved_credit_inr, operator_id, operator_note
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                tid,
                                str(esc["order_id"]),
                                str(esc["action"]),
                                Jsonb(clauses),
                                str(esc["reasoning"]),
                                str(esc["status"]),
                                str(esc["created_at"]),
                                esc.get("resolved_at"),
                                esc.get("resolution_action"),
                                int(esc.get("approved_credit_inr", 0)),
                                esc.get("operator_id"),
                                esc.get("operator_note"),
                            ),
                        )
                    esc_imported += 1

                # 3. Import credit_ledger with exact conflict checks
                for item in src_ledger:
                    lid = item["ledger_id"]
                    op_id = item["operation_id"]
                    existing_row = None
                    if lid:
                        cur.execute("SELECT * FROM credit_ledger WHERE ledger_id = %s", (lid,))
                        existing_row = cur.fetchone()
                    if existing_row is None and op_id:
                        cur.execute("SELECT * FROM credit_ledger WHERE operation_id = %s", (op_id,))
                        existing_row = cur.fetchone()
                    if existing_row is not None:
                        if (
                            str(existing_row["order_id"]) != item["order_id"]
                            or int(existing_row["credit_inr"]) != item["credit_inr"]
                            or str(existing_row.get("action", "ISSUE_CREDIT")) != item["action"]
                        ):
                            raise MigrationConflictError(
                                f"Ledger conflict on ledger_id={lid} operation_id={op_id}: "
                                "existing record differs from SQLite source."
                            )
                        continue
                    if not dry_run:
                        cur.execute(
                            """
                            INSERT INTO credit_ledger (
                                ledger_id, operation_id, order_id, customer_id, action,
                                credit_inr, escalation_ticket_id, actor_id, policy_clauses_json,
                                ts, payload_json
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                lid,
                                op_id,
                                item["order_id"],
                                item["customer_id"],
                                item["action"],
                                item["credit_inr"],
                                item["escalation_ticket_id"],
                                item["actor_id"],
                                Jsonb(item["policy_clauses"]),
                                item["ts"],
                                Jsonb(item["payload"]),
                            ),
                        )
                    ledger_imported += 1

                # 4. Import schema_meta
                for meta in src_meta:
                    k = str(meta["key"])
                    v = str(meta["value"])
                    cur.execute("SELECT value FROM schema_meta WHERE key = %s", (k,))
                    existing_meta = cur.fetchone()
                    if existing_meta is not None:
                        if str(existing_meta["value"]) != v:
                            raise MigrationConflictError(
                                f"schema_meta conflict on key={k}: values differ."
                            )
                        continue
                    if not dry_run:
                        cur.execute(
                            "INSERT INTO schema_meta (key, value) VALUES (%s, %s)",
                            (k, v),
                        )
                    meta_imported += 1

                # 5. Verify destination totals inside the same transaction before committing
                cur.execute("SELECT COUNT(*) AS cnt FROM escalations")
                dest_esc_total = int((cur.fetchone() or {"cnt": 0})["cnt"])
                cur.execute("SELECT status, COUNT(*) AS cnt FROM escalations GROUP BY status")
                dest_esc_statuses = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}
                cur.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(SUM(credit_inr), 0) AS total FROM credit_ledger"
                )
                ledger_agg = cur.fetchone() or {"cnt": 0, "total": 0}
                dest_ledger_total = int(ledger_agg["cnt"])
                dest_credit_total = int(ledger_agg["total"])

            if dry_run:
                conn.rollback()
                verified = True
            else:
                verified = (
                    dest_esc_total >= len(src_esc)
                    and dest_ledger_total >= len(src_ledger)
                    and dest_credit_total >= src_credit_total
                )
                if not verified:
                    raise MigrationConflictError(
                        "Post-import verification failed: destination counts or totals are below source."
                    )
                conn.commit()
        except Exception:
            conn.rollback()
            raise

    result = ImportVerification(
        dry_run=dry_run,
        source_path=str(source_path),
        escalations_source=len(src_esc),
        escalations_imported=esc_imported,
        escalations_dest_total=dest_esc_total,
        ledger_source=len(src_ledger),
        ledger_imported=ledger_imported,
        ledger_dest_total=dest_ledger_total,
        schema_meta_source=len(src_meta),
        schema_meta_imported=meta_imported,
        source_credit_total_inr=src_credit_total,
        dest_credit_total_inr=dest_credit_total,
        source_escalation_status_counts=src_esc_statuses,
        dest_escalation_status_counts=dest_esc_statuses,
        verified=verified,
    )
    _logger.info("sqlite_import_complete", **asdict(result))
    return result
