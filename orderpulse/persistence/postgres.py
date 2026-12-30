"""PostgreSQL implementation of OrderPulse persistence, atomic ledger, idempotency, outbox & jobs."""

from __future__ import annotations

import contextlib
import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from orderpulse.core.logging import get_logger, mask_pii
from orderpulse.core.schemas import to_int
from orderpulse.persistence.errors import (
    DuplicateOrderCreditError,
    IdempotencyConflictError,
    OperationInProgressError,
)
from orderpulse.persistence.migrations import apply_postgres_migrations

_logger = get_logger("orderpulse.persistence.postgres")


def canonical_request_fingerprint(
    *,
    order_id: str,
    customer_id: str,
    channel: str,
    message: str,
) -> str:
    """Compute canonical SHA-256 fingerprint for idempotency payload mismatch detection."""
    payload = {
        "order_id": order_id.strip(),
        "customer_id": customer_id.strip(),
        "channel": channel.strip().lower(),
        "message": " ".join(message.strip().split()),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_audit_text(text: str, limit: int = 240) -> str:
    return mask_pii(text).strip()[:limit]


def _safe_rollback(conn: psycopg.Connection[Any]) -> None:
    """Roll back only healthy open connections so dead sockets never mask root errors."""
    if not conn.closed and not conn.broken:
        with contextlib.suppress(psycopg.Error):
            conn.rollback()


class PostgresLedgerRepository:
    """Bounded-pool PostgreSQL repository enforcing financial, idempotency, outbox, and job invariants."""

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        connect_timeout_s: float = 5.0,
        statement_timeout_ms: int = 5000,
        auto_migrate: bool = False,
    ) -> None:
        """Initialize bounded ``psycopg_pool.ConnectionPool`` with statement timeout."""
        self._database_url = database_url
        self._max_size = max_size
        self._connect_timeout_s = connect_timeout_s
        if auto_migrate:
            apply_postgres_migrations(database_url, connect_timeout_s=connect_timeout_s)

        conn_kwargs: dict[str, Any] = {
            "autocommit": False,
            "row_factory": dict_row,
            "connect_timeout": max(1, int(connect_timeout_s)),
            "options": f"-c statement_timeout={int(statement_timeout_ms)}",
        }
        self._pool: ConnectionPool[psycopg.Connection[dict[str, Any]]] = ConnectionPool(
            conninfo=database_url,
            connection_class=cast("type[psycopg.Connection[dict[str, Any]]]", psycopg.Connection),
            min_size=min_size,
            max_size=max_size,
            timeout=connect_timeout_s,
            check=ConnectionPool.check_connection,
            kwargs=conn_kwargs,
            open=True,
        )

    def close(self) -> None:
        """Close the bounded connection pool cleanly."""
        self._pool.close()

    def ping(self, timeout_s: float = 2.0) -> tuple[bool, str]:
        """Short-timeout DB readiness probe returning ``(ok, detail)``."""
        try:
            with self._pool.connection(timeout=timeout_s) as conn, conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                row = cur.fetchone()
                _safe_rollback(conn)
            return (bool(row and row["ok"] == 1), "ok")
        except Exception as exc:
            return False, mask_pii(type(exc).__name__)

    def get_pool_stats(self) -> dict[str, int]:
        """Expose low-cardinality connection pool utilization counters."""
        stats = self._pool.get_stats()
        pool_size = int(stats.get("pool_size", 0))
        pool_available = int(stats.get("pool_available", 0))
        return {
            "pool_size": pool_size,
            "pool_in_use": max(0, pool_size - pool_available),
            "pool_available": pool_available,
            "pool_max": self._max_size,
            "requests_waiting": int(stats.get("requests_waiting", 0)),
        }

    # ------------------------------------------------------------------
    # Legacy LedgerRepository-compatible methods
    # ------------------------------------------------------------------
    def load_ledger(self) -> list[dict[str, object]]:
        """Load committed ledger entries ordered oldest-to-newest."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM credit_ledger ORDER BY id ASC")
            rows = cur.fetchall()
            _safe_rollback(conn)
        out: list[dict[str, object]] = []
        for row in rows:
            val = row["payload_json"]
            if isinstance(val, dict):
                out.append(cast(dict[str, object], val))
        return out

    def append_ledger_entry(self, entry: dict[str, object]) -> bool:
        """Atomically persist one autonomous credit per order using advisory lock + unique index."""
        ledger_id = str(entry.get("ledger_id") or f"LDG-{uuid.uuid4().hex[:10].upper()}")
        op_id_raw = entry.get("operation_id")
        op_id = str(op_id_raw) if isinstance(op_id_raw, str) and op_id_raw else None
        order_id = str(entry.get("order_id", ""))
        customer_id_raw = entry.get("customer_id")
        customer_id = (
            str(customer_id_raw) if isinstance(customer_id_raw, str) and customer_id_raw else None
        )
        action = str(entry.get("action") or "ISSUE_CREDIT")
        if action not in {"ISSUE_CREDIT", "OPERATOR_CREDIT", "ADJUSTMENT"}:
            action = "ISSUE_CREDIT"
        credit_inr = to_int(entry.get("credit_inr"), 0)
        if credit_inr < 0:
            raise ValueError("credit_inr must be non-negative integer INR")
        esc_raw = entry.get("escalation_ticket_id")
        esc_ticket_id = str(esc_raw) if isinstance(esc_raw, str) and esc_raw else None
        actor_id = str(entry.get("operator_id") or customer_id or "agent")
        clauses_raw = entry.get("clauses", [])
        clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
        ts = str(entry.get("ts") or datetime.now(UTC).isoformat())

        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s))",
                        (f"order_credit:{order_id}",),
                    )
                    if action == "ISSUE_CREDIT" and credit_inr > 0:
                        cur.execute(
                            """
                            SELECT 1 FROM credit_ledger
                            WHERE order_id = %s AND credit_inr > 0
                            LIMIT 1
                            """,
                            (order_id,),
                        )
                        if cur.fetchone() is not None:
                            conn.commit()
                            return False
                    cur.execute(
                        """
                        INSERT INTO credit_ledger (
                            ledger_id, operation_id, order_id, customer_id, action,
                            credit_inr, escalation_ticket_id, actor_id, policy_clauses_json,
                            ts, payload_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING
                        RETURNING id
                        """,
                        (
                            ledger_id,
                            op_id,
                            order_id,
                            customer_id,
                            action,
                            credit_inr,
                            esc_ticket_id,
                            actor_id,
                            Jsonb(clauses),
                            ts,
                            Jsonb(entry),
                        ),
                    )
                    inserted = cur.fetchone() is not None
                conn.commit()
                return inserted
            except Exception:
                _safe_rollback(conn)
                raise

    def get_order_credit_total(self, order_id: str) -> int:
        """Sum committed integer INR credits for ``order_id`` directly from PostgreSQL."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(SUM(credit_inr), 0) AS total FROM credit_ledger WHERE order_id = %s",
                (order_id,),
            )
            row = cur.fetchone()
            _safe_rollback(conn)
        return int(row["total"]) if row is not None else 0

    def get_committed_entry(self, operation_id: str) -> dict[str, object] | None:
        """Fetch committed ledger payload for ``operation_id`` directly from PostgreSQL."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json FROM credit_ledger WHERE operation_id = %s",
                (operation_id,),
            )
            row = cur.fetchone()
            _safe_rollback(conn)
        if row is None or not isinstance(row["payload_json"], dict):
            return None
        return cast(dict[str, object], row["payload_json"])

    def import_legacy_entries_once(
        self,
        source_key: str,
        entries: list[dict[str, object]],
    ) -> int:
        """Atomically import legacy ledger entries once per ``source_key``."""
        if not entries:
            return 0
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT value FROM schema_meta WHERE key = %s FOR UPDATE",
                        (source_key,),
                    )
                    if cur.fetchone() is not None:
                        conn.commit()
                        return 0
                    imported = 0
                    for entry in entries:
                        op_id_raw = entry.get("operation_id")
                        op_id = str(op_id_raw) if isinstance(op_id_raw, str) and op_id_raw else None
                        ledger_id_raw = entry.get("ledger_id")
                        ledger_id = (
                            str(ledger_id_raw)
                            if isinstance(ledger_id_raw, str) and ledger_id_raw
                            else f"LDG-{uuid.uuid4().hex[:10].upper()}"
                        )
                        action = str(entry.get("action") or "ISSUE_CREDIT")
                        if action not in {"ISSUE_CREDIT", "OPERATOR_CREDIT", "ADJUSTMENT"}:
                            action = "ISSUE_CREDIT"
                        clauses_raw = entry.get("clauses", [])
                        clauses = (
                            [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
                        )
                        cur.execute(
                            """
                            INSERT INTO credit_ledger (
                                ledger_id, operation_id, order_id, customer_id, action,
                                credit_inr, escalation_ticket_id, actor_id, policy_clauses_json,
                                ts, payload_json
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            RETURNING id
                            """,
                            (
                                ledger_id,
                                op_id,
                                str(entry.get("order_id", "")),
                                entry.get("customer_id"),
                                action,
                                to_int(entry.get("credit_inr"), 0),
                                entry.get("escalation_ticket_id"),
                                str(entry.get("operator_id") or "legacy-import"),
                                Jsonb(clauses),
                                str(entry.get("ts") or datetime.now(UTC).isoformat()),
                                Jsonb(entry),
                            ),
                        )
                        if cur.fetchone() is not None:
                            imported += 1
                    cur.execute(
                        "INSERT INTO schema_meta (key, value) VALUES (%s, %s)",
                        (source_key, datetime.now(UTC).isoformat()),
                    )
                conn.commit()
                return imported
            except Exception:
                _safe_rollback(conn)
                raise

    @staticmethod
    def _row_to_ticket(row: dict[str, Any]) -> dict[str, object]:
        clauses_raw = row.get("clauses_json", [])
        clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
        created_at = str(row["created_at"])
        return {
            "escalation_ticket_id": str(row["escalation_ticket_id"]),
            "order_id": str(row["order_id"]),
            "action": str(row["action"]),
            "clauses": clauses,
            "reasoning": str(row["reasoning"]),
            "status": str(row["status"]),
            "created_at": created_at,
            "ts": created_at,
            "resolved_at": str(row["resolved_at"]) if row["resolved_at"] is not None else None,
            "resolution_action": (
                str(row["resolution_action"]) if row["resolution_action"] is not None else None
            ),
            "approved_credit_inr": int(row["approved_credit_inr"]),
            "operator_id": str(row["operator_id"]) if row["operator_id"] is not None else None,
            "operator_note": (
                str(row["operator_note"]) if row["operator_note"] is not None else None
            ),
        }

    def create_escalation(self, ticket: dict[str, object]) -> None:
        """Persist a new ``PENDING`` escalation ticket."""
        clauses_raw = ticket.get("clauses", [])
        clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
        created_at = str(
            ticket.get("created_at") or ticket.get("ts") or datetime.now(UTC).isoformat()
        )
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO escalations (
                            escalation_ticket_id, order_id, action, clauses_json,
                            reasoning, status, created_at
                        )
                        VALUES (%s, %s, %s, %s, %s, 'PENDING', %s)
                        ON CONFLICT (escalation_ticket_id) DO NOTHING
                        """,
                        (
                            str(ticket["escalation_ticket_id"]),
                            str(ticket["order_id"]),
                            str(ticket.get("action", "ESCALATE")),
                            Jsonb(clauses),
                            _sanitize_audit_text(str(ticket.get("reasoning", "")), 500),
                            created_at,
                        ),
                    )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise

    def list_escalations(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        """List escalation tickets newest-first."""
        safe_limit = max(1, min(int(limit), 500))
        with self._pool.connection() as conn, conn.cursor() as cur:
            if status:
                cur.execute(
                    """
                    SELECT * FROM escalations
                    WHERE status = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (status.upper(), safe_limit),
                )
            else:
                cur.execute(
                    "SELECT * FROM escalations ORDER BY created_at DESC LIMIT %s",
                    (safe_limit,),
                )
            rows = cur.fetchall()
            _safe_rollback(conn)
        return [self._row_to_ticket(r) for r in rows]

    def resolve_escalation(
        self,
        ticket_id: str,
        resolution_action: str,
        approved_credit_inr: int,
        operator_id: str,
        note: str,
        trace_id: str = "",
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        """Atomically transition a ``PENDING`` escalation to ``RESOLVED`` and emit audit + outbox."""
        now_iso = datetime.now(UTC).isoformat()
        clean_note = _sanitize_audit_text(note, 500)
        ledger_entry: dict[str, object] | None = None

        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT * FROM escalations WHERE escalation_ticket_id = %s FOR UPDATE",
                        (ticket_id,),
                    )
                    existing = cur.fetchone()
                    if existing is None:
                        raise KeyError(f"Escalation ticket not found: {ticket_id}")
                    if str(existing["status"]) != "PENDING":
                        raise ValueError(f"Escalation ticket {ticket_id} is already resolved")

                    order_id = str(existing["order_id"])
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s))",
                        (f"order_credit:{order_id}",),
                    )
                    cur.execute(
                        """
                        UPDATE escalations
                        SET status = 'RESOLVED',
                            resolved_at = %s,
                            resolution_action = %s,
                            approved_credit_inr = %s,
                            operator_id = %s,
                            operator_note = %s
                        WHERE escalation_ticket_id = %s AND status = 'PENDING'
                        RETURNING *
                        """,
                        (
                            now_iso,
                            resolution_action,
                            approved_credit_inr,
                            operator_id,
                            clean_note,
                            ticket_id,
                        ),
                    )
                    updated = cur.fetchone()
                    if updated is None:
                        raise ValueError(f"Escalation ticket {ticket_id} is already resolved")

                    clauses_raw = existing.get("clauses_json", [])
                    clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []

                    if resolution_action == "APPROVE_CREDIT" and approved_credit_inr > 0:
                        ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
                        op_id = f"esc:{ticket_id}"
                        ledger_entry = {
                            "ledger_id": ledger_id,
                            "operation_id": op_id,
                            "escalation_ticket_id": ticket_id,
                            "order_id": order_id,
                            "action": "OPERATOR_CREDIT",
                            "credit_inr": approved_credit_inr,
                            "clauses": clauses,
                            "operator_id": operator_id,
                            "reasoning_summary": clean_note
                            or f"Approved by {operator_id} via HITL queue",
                            "ts": now_iso,
                        }
                        cur.execute(
                            """
                            INSERT INTO credit_ledger (
                                ledger_id, operation_id, order_id, action, credit_inr,
                                escalation_ticket_id, actor_id, policy_clauses_json, ts, payload_json
                            )
                            VALUES (%s, %s, %s, 'OPERATOR_CREDIT', %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                ledger_id,
                                op_id,
                                order_id,
                                approved_credit_inr,
                                ticket_id,
                                operator_id,
                                Jsonb(clauses),
                                now_iso,
                                Jsonb(ledger_entry),
                            ),
                        )

                    self._insert_audit_cur(
                        cur,
                        trace_id=trace_id or f"tr_{uuid.uuid4().hex[:12]}",
                        actor_type="operator",
                        actor_id=operator_id,
                        order_id=order_id,
                        operation_id=f"esc:{ticket_id}",
                        event_type="operator_escalation_resolved",
                        amount_inr=approved_credit_inr,
                        policy_clauses=clauses,
                        outcome=resolution_action,
                        guardrail_flags=[],
                        metadata={"ticket_id": ticket_id},
                    )
                    if resolution_action == "APPROVE_CREDIT" and approved_credit_inr > 0:
                        self._insert_notification_outbox_cur(
                            cur,
                            order_id=order_id,
                            channel="chat",
                            action="OPERATOR_CREDIT",
                            message_summary=(
                                f"Specialist approved ₹{approved_credit_inr} wallet credit for order {order_id}."
                            ),
                            policy_clauses=clauses,
                            trace_id=trace_id or f"tr_{uuid.uuid4().hex[:12]}",
                            aggregate_id=ticket_id,
                            event_type="escalation_credit_notification",
                        )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise
        return self._row_to_ticket(updated), ledger_entry

    # ------------------------------------------------------------------
    # Phase 3: Distributed Idempotency & Atomic Resolution Bundle
    # ------------------------------------------------------------------
    def claim_or_replay_operation(
        self,
        *,
        operation_scope: str,
        idempotency_key: str,
        operation_id: str,
        order_id: str,
        actor_id: str,
        request_fingerprint: str,
        trace_id: str,
        lease_token: str,
        lease_seconds: int = 30,
    ) -> dict[str, object] | None:
        """Atomically claim an idempotent execution lease or replay committed response.

        Returns:
            ``response_json`` dict if already ``COMPLETED`` with matching fingerprint;
            ``None`` if this caller successfully claimed the ``IN_PROGRESS`` lease.

        Raises:
            IdempotencyConflictError: Key reused with a different request fingerprint.
            OperationInProgressError: Key currently executing under an active lease.
        """
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s))",
                        (f"idem:{operation_scope}:{idempotency_key}",),
                    )
                    cur.execute(
                        """
                        INSERT INTO idempotent_operations (
                            operation_scope, idempotency_key, operation_id, order_id,
                            actor_id, request_fingerprint, status, lease_expires_at,
                            trace_id, created_at, updated_at, lease_token
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, 'IN_PROGRESS', %s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING
                        RETURNING operation_id
                        """,
                        (
                            operation_scope,
                            idempotency_key,
                            operation_id,
                            order_id,
                            actor_id,
                            request_fingerprint,
                            lease_until,
                            trace_id,
                            now,
                            now,
                            lease_token,
                        ),
                    )
                    if cur.fetchone() is not None:
                        conn.commit()
                        return None

                    cur.execute(
                        """
                        SELECT * FROM idempotent_operations
                        WHERE operation_scope = %s AND idempotency_key = %s
                        FOR UPDATE
                        """,
                        (operation_scope, idempotency_key),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise OperationInProgressError(operation_scope, idempotency_key)

                    if str(row["request_fingerprint"]) != request_fingerprint:
                        raise IdempotencyConflictError(operation_scope, idempotency_key)

                    status = str(row["status"])
                    if status == "COMPLETED" and isinstance(row.get("response_json"), dict):
                        conn.commit()
                        return cast(dict[str, object], row["response_json"])

                    expires = row.get("lease_expires_at")
                    if status == "IN_PROGRESS" and isinstance(expires, datetime) and expires > now:
                        raise OperationInProgressError(
                            operation_scope, idempotency_key, retry_after_s=1
                        )

                    # Reclaim expired lease (crashed worker) or retry after FAILED
                    cur.execute(
                        """
                        UPDATE idempotent_operations
                        SET status = 'IN_PROGRESS',
                            lease_expires_at = %s,
                            error_detail = NULL,
                            lease_token = %s,
                            trace_id = %s,
                            updated_at = %s
                        WHERE operation_scope = %s AND idempotency_key = %s
                        """,
                        (lease_until, lease_token, trace_id, now, operation_scope, idempotency_key),
                    )
                conn.commit()
                return None
            except Exception:
                _safe_rollback(conn)
                raise

    def release_failed_operation(
        self,
        *,
        operation_scope: str,
        idempotency_key: str,
        error_detail: str,
        lease_token: str,
    ) -> None:
        """Mark an ``IN_PROGRESS`` operation as ``FAILED`` so safe retries can proceed."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE idempotent_operations
                        SET status = 'FAILED',
                            lease_expires_at = NULL,
                            error_detail = %s,
                            updated_at = %s
                        WHERE operation_scope = %s
                          AND idempotency_key = %s
                          AND status = 'IN_PROGRESS'
                          AND lease_token = %s
                        """,
                        (
                            _sanitize_audit_text(error_detail, 300),
                            now,
                            operation_scope,
                            idempotency_key,
                            lease_token,
                        ),
                    )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise

    def commit_resolution_bundle(
        self,
        *,
        operation_scope: str,
        idempotency_key: str,
        operation_id: str,
        order_id: str,
        customer_id: str,
        channel: str,
        decision: dict[str, object],
        guardrail_flags: list[str],
        trace_id: str,
        lease_token: str,
        model_version: str = "",
        fallback_used: bool = False,
        fail_before_commit_hook: Any | None = None,
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Commit ledger/escalation + idempotent response + audit event + outbox in ONE ACID transaction.

        Returns:
            ``(final_decision_dict, action_result_dict)``.
        """
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        action = str(decision.get("action", "NOTIFY"))
        proposed_credit = max(0, to_int(decision.get("credit_inr"), 0))
        clauses_raw = decision.get("policy_clauses", [])
        clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
        cust_msg = str(decision.get("customer_message", ""))
        reasoning = _sanitize_audit_text(str(decision.get("reasoning_summary", "")), 300)
        flags = list(guardrail_flags)

        final_decision = dict(decision)
        action_result: dict[str, object] = {
            "status": "EXECUTED",
            "final_credit_inr": 0,
            "ledger_id": None,
            "escalation_ticket_id": None,
        }

        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    # Lock and fence the attempt before any financial or notification writes.
                    cur.execute(
                        """
                        SELECT operation_id FROM idempotent_operations
                        WHERE operation_scope = %s AND idempotency_key = %s
                          AND status = 'IN_PROGRESS' AND lease_token = %s
                          AND lease_expires_at > clock_timestamp()
                        FOR UPDATE
                        """,
                        (operation_scope, idempotency_key, lease_token),
                    )
                    owned = cur.fetchone()
                    if owned is None or str(owned["operation_id"]) != operation_id:
                        raise OperationInProgressError(operation_scope, idempotency_key)
                    # Serialize per-order financial transitions across all API processes
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s))",
                        (f"order_credit:{order_id}",),
                    )
                    outcome = action
                    committed_amount = 0

                    if action == "ISSUE_CREDIT" and proposed_credit > 0:
                        cur.execute(
                            """
                            SELECT 1 FROM credit_ledger
                            WHERE order_id = %s AND credit_inr > 0
                            LIMIT 1
                            """,
                            (order_id,),
                        )
                        if cur.fetchone() is not None:
                            action_result = {
                                "status": "SKIPPED",
                                "final_credit_inr": 0,
                                "ledger_id": None,
                                "escalation_ticket_id": None,
                            }
                            if "duplicate_order_credit_blocked" not in flags:
                                flags.append("duplicate_order_credit_blocked")
                            outcome = "DUPLICATE_BLOCKED"
                        else:
                            ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
                            ledger_entry: dict[str, object] = {
                                "ledger_id": ledger_id,
                                "operation_id": operation_id,
                                "order_id": order_id,
                                "customer_id": customer_id,
                                "action": "ISSUE_CREDIT",
                                "credit_inr": proposed_credit,
                                "clauses": clauses,
                                "customer_message": cust_msg,
                                "language": str(decision.get("language", "en")),
                                "reasoning_summary": reasoning,
                                "ts": now_iso,
                            }
                            try:
                                cur.execute(
                                    """
                                    INSERT INTO credit_ledger (
                                        ledger_id, operation_id, order_id, customer_id, action,
                                        credit_inr, escalation_ticket_id, actor_id,
                                        policy_clauses_json, ts, payload_json
                                    )
                                    VALUES (%s, %s, %s, %s, 'ISSUE_CREDIT', %s, NULL, %s, %s, %s, %s)
                                    """,
                                    (
                                        ledger_id,
                                        operation_id,
                                        order_id,
                                        customer_id,
                                        proposed_credit,
                                        "agent",
                                        Jsonb(clauses),
                                        now_iso,
                                        Jsonb(ledger_entry),
                                    ),
                                )
                            except psycopg.errors.UniqueViolation as exc:
                                raise DuplicateOrderCreditError(
                                    f"Order {order_id} already received an autonomous credit."
                                ) from exc
                            committed_amount = proposed_credit
                            action_result = {
                                "status": "EXECUTED",
                                "final_credit_inr": proposed_credit,
                                "ledger_id": ledger_id,
                                "escalation_ticket_id": None,
                            }
                            outcome = "CREDIT_COMMITTED"

                    elif action == "ESCALATE":
                        ticket_id = f"ESC-{uuid.uuid4().hex[:10].upper()}"
                        cur.execute(
                            """
                            INSERT INTO escalations (
                                escalation_ticket_id, order_id, action, clauses_json,
                                reasoning, status, created_at
                            )
                            VALUES (%s, %s, 'ESCALATE', %s, %s, 'PENDING', %s)
                            """,
                            (ticket_id, order_id, Jsonb(clauses), reasoning, now_iso),
                        )
                        action_result = {
                            "status": "ESCALATED",
                            "final_credit_inr": 0,
                            "ledger_id": None,
                            "escalation_ticket_id": ticket_id,
                        }
                        outcome = "ESCALATED"

                    if action in {"NOTIFY", "REROUTE_ALERT", "ISSUE_CREDIT", "ESCALATE"}:
                        msg_summary = _sanitize_audit_text(cust_msg, 260)
                        if action == "ISSUE_CREDIT" and outcome == "DUPLICATE_BLOCKED":
                            msg_summary = f"Duplicate credit blocked for order {order_id}; prior credit remains applied."
                        self._insert_notification_outbox_cur(
                            cur,
                            order_id=order_id,
                            channel=channel,
                            action=action,
                            message_summary=msg_summary,
                            policy_clauses=clauses,
                            trace_id=trace_id,
                            aggregate_id=operation_id,
                            event_type="customer_notification",
                        )

                    self._insert_audit_cur(
                        cur,
                        trace_id=trace_id,
                        actor_type="agent",
                        actor_id="orderpulse-agent",
                        order_id=order_id,
                        operation_id=operation_id,
                        event_type="agent_resolution_committed",
                        amount_inr=committed_amount,
                        policy_clauses=clauses,
                        outcome=outcome,
                        guardrail_flags=flags,
                        metadata={
                            "customer_id": customer_id,
                            "model_version": model_version,
                            "fallback_used": fallback_used,
                            "channel": channel,
                        },
                    )

                    response_bundle: dict[str, object] = {
                        "decision": final_decision,
                        "action_result": action_result,
                        "guardrail_flags": flags,
                        "fallback_used": fallback_used,
                    }
                    cur.execute(
                        """
                        UPDATE idempotent_operations
                        SET status = 'COMPLETED',
                            lease_expires_at = NULL,
                            response_json = %s,
                            trace_id = %s,
                            updated_at = %s
                        WHERE operation_scope = %s AND idempotency_key = %s
                        """,
                        (Jsonb(response_bundle), trace_id, now, operation_scope, idempotency_key),
                    )
                    if callable(fail_before_commit_hook):
                        fail_before_commit_hook()
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise
        return final_decision, action_result

    def _insert_audit_cur(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        *,
        trace_id: str,
        actor_type: str,
        actor_id: str,
        order_id: str,
        operation_id: str,
        event_type: str,
        amount_inr: int,
        policy_clauses: list[str],
        outcome: str,
        guardrail_flags: list[str],
        metadata: dict[str, object],
    ) -> None:
        safe_meta = {
            k: mask_pii(v) if isinstance(v, str) else v
            for k, v in metadata.items()
            if k.lower() not in {"token", "api_key", "password", "secret", "authorization"}
        }
        cur.execute(
            """
            INSERT INTO financial_audit_events (
                event_id, trace_id, actor_type, actor_id, order_id, operation_id,
                event_type, amount_inr, policy_clauses_json, outcome,
                guardrail_flags_json, metadata_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                f"AUD-{uuid.uuid4().hex[:14].upper()}",
                trace_id,
                actor_type,
                actor_id,
                order_id,
                operation_id,
                event_type,
                max(0, amount_inr),
                Jsonb(policy_clauses),
                outcome,
                Jsonb(guardrail_flags),
                Jsonb(safe_meta),
            ),
        )

    def _insert_notification_outbox_cur(
        self,
        cur: psycopg.Cursor[dict[str, Any]],
        *,
        order_id: str,
        channel: str,
        action: str,
        message_summary: str,
        policy_clauses: list[str],
        trace_id: str,
        aggregate_id: str,
        event_type: str,
    ) -> str:
        event_id = f"EVT-{uuid.uuid4().hex[:14].upper()}"
        job_id = f"JOB-{uuid.uuid4().hex[:14].upper()}"
        delivery_id = f"NTF-{uuid.uuid4().hex[:14].upper()}"
        payload: dict[str, object] = {
            "event_id": event_id,
            "job_id": job_id,
            "job_type": "notification_delivery",
            "order_id": order_id,
            "channel": channel,
            "action": action,
            "message_summary": _sanitize_audit_text(message_summary, 280),
            "policy_clauses": policy_clauses,
            "trace_id": trace_id,
        }
        cur.execute(
            """
            INSERT INTO outbox_events (
                event_id, event_type, aggregate_type, aggregate_id,
                order_id, payload_json, trace_id, status
            )
            VALUES (%s, %s, 'order_resolution', %s, %s, %s, %s, 'PENDING')
            """,
            (event_id, event_type, aggregate_id, order_id, Jsonb(payload), trace_id),
        )
        cur.execute(
            """
            INSERT INTO notification_deliveries (
                delivery_id, event_id, order_id, channel, action,
                message_summary, adapter_name, status, attempts
            )
            VALUES (%s, %s, %s, %s, %s, %s, 'pending_dispatch', 'queued', 0)
            """,
            (
                delivery_id,
                event_id,
                order_id,
                channel,
                action,
                _sanitize_audit_text(message_summary, 280),
            ),
        )
        cur.execute(
            """
            INSERT INTO background_jobs (
                job_id, event_id, job_type, payload_json, trace_id, status
            )
            VALUES (%s, %s, 'notification_delivery', %s, %s, 'queued')
            """,
            (job_id, event_id, Jsonb(payload), trace_id),
        )
        return event_id

    # ------------------------------------------------------------------
    # Outbox, Durable Jobs, and Notification Delivery Methods
    # ------------------------------------------------------------------
    def claim_outbox_events(
        self,
        *,
        worker_id: str,
        batch_size: int = 50,
        lease_seconds: int = 30,
    ) -> list[dict[str, object]]:
        """Claim pending or lease-expired outbox events with ``FOR UPDATE SKIP LOCKED``."""
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        WITH candidates AS (
                            SELECT event_id FROM outbox_events
                            WHERE status = 'PENDING'
                              AND next_attempt_at <= %s
                              AND (lease_expires_at IS NULL OR lease_expires_at <= %s)
                            ORDER BY created_at ASC
                            LIMIT %s
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE outbox_events AS o
                        SET locked_by = %s,
                            lease_expires_at = %s,
                            attempts = o.attempts + 1
                        FROM candidates
                        WHERE o.event_id = candidates.event_id
                        RETURNING o.*
                        """,
                        (now, now, batch_size, worker_id, lease_until),
                    )
                    rows = cur.fetchall()
                conn.commit()
                return [dict(r) for r in rows]
            except Exception:
                _safe_rollback(conn)
                raise

    def mark_outbox_published(self, event_id: str) -> None:
        """Mark an outbox event as published after durable broker acknowledgement."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE outbox_events
                        SET status = 'PUBLISHED',
                            published_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = NULL
                        WHERE event_id = %s
                        """,
                        (now, event_id),
                    )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise

    def mark_outbox_retry(self, event_id: str, error: str, delay_seconds: float) -> str:
        """Return an outbox event to ``PENDING`` with backoff or mark ``FAILED`` after max attempts."""
        now = datetime.now(UTC)
        next_at = now + timedelta(seconds=max(0.1, delay_seconds))
        clean_err = _sanitize_audit_text(error, 300)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE outbox_events
                        SET status = CASE WHEN attempts >= max_attempts THEN 'FAILED' ELSE 'PENDING' END,
                            next_attempt_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = %s
                        WHERE event_id = %s
                        RETURNING status
                        """,
                        (next_at, clean_err, event_id),
                    )
                    row = cur.fetchone()
                conn.commit()
                return str(row["status"]) if row else "FAILED"
            except Exception:
                _safe_rollback(conn)
                raise

    def enqueue_eval_job(
        self,
        *,
        payload: dict[str, object],
        trace_id: str = "",
        max_attempts: int = 3,
        timeout_seconds: int = 60,
    ) -> str:
        """Enqueue a durable read-only ``eval_task`` job via transactional outbox."""
        event_id = f"EVT-{uuid.uuid4().hex[:14].upper()}"
        job_id = f"JOB-{uuid.uuid4().hex[:14].upper()}"
        full_payload: dict[str, object] = {
            **payload,
            "event_id": event_id,
            "job_id": job_id,
            "job_type": "eval_task",
            "trace_id": trace_id or f"tr_{uuid.uuid4().hex[:12]}",
        }
        order_id = str(payload.get("order_id") or "EVAL-BATCH")
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO outbox_events (
                            event_id, event_type, aggregate_type, aggregate_id,
                            order_id, payload_json, trace_id, status, max_attempts
                        )
                        VALUES (%s, 'eval_task', 'eval', %s, %s, %s, %s, 'PENDING', %s)
                        """,
                        (
                            event_id,
                            job_id,
                            order_id,
                            Jsonb(full_payload),
                            full_payload["trace_id"],
                            max_attempts,
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO background_jobs (
                            job_id, event_id, job_type, payload_json, trace_id,
                            status, max_attempts, timeout_seconds
                        )
                        VALUES (%s, %s, 'eval_task', %s, %s, 'queued', %s, %s)
                        """,
                        (
                            job_id,
                            event_id,
                            Jsonb(full_payload),
                            full_payload["trace_id"],
                            max_attempts,
                            timeout_seconds,
                        ),
                    )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise
        return job_id

    def claim_job(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_seconds: int = 30,
    ) -> dict[str, object] | None:
        """Atomically transition a ``queued``/``retrying``/lease-expired job to ``running``."""
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT * FROM background_jobs WHERE job_id = %s FOR UPDATE
                        """,
                        (job_id,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        conn.commit()
                        return None
                    status = str(row["status"])
                    expires = row.get("lease_expires_at")
                    if status == "succeeded" or status == "failed":
                        conn.commit()
                        return None
                    if status == "running" and isinstance(expires, datetime) and expires > now:
                        conn.commit()
                        return None
                    cur.execute(
                        """
                        UPDATE background_jobs
                        SET status = 'running',
                            attempts = attempts + 1,
                            lease_generation = lease_generation + 1,
                            started_at = %s,
                            locked_by = %s,
                            lease_expires_at = %s,
                            updated_at = %s
                        WHERE job_id = %s
                        RETURNING *
                        """,
                        (now, worker_id, lease_until, now, job_id),
                    )
                    claimed = cur.fetchone()
                conn.commit()
                return dict(claimed) if claimed else None
            except Exception:
                _safe_rollback(conn)
                raise

    def renew_job_lease(
        self, job_id: str, *, worker_id: str, generation: int, lease_seconds: int
    ) -> bool:
        """Renew only the currently owned, unexpired attempt."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE background_jobs
                SET lease_expires_at = clock_timestamp() + %s * interval '1 second'
                WHERE job_id = %s AND status = 'running' AND locked_by = %s
                  AND lease_generation = %s AND lease_expires_at > clock_timestamp()
                RETURNING job_id
                """,
                (lease_seconds, job_id, worker_id, generation),
            )
            return cur.fetchone() is not None

    def mark_job_succeeded(
        self, job_id: str, result: dict[str, object], *, worker_id: str, generation: int
    ) -> bool:
        """Transition a running job to terminal ``succeeded`` state."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE background_jobs
                        SET status = 'succeeded',
                            completed_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = NULL,
                            error_class = NULL,
                            result_json = %s,
                            updated_at = %s
                        WHERE job_id = %s AND status = 'running'
                          AND locked_by = %s AND lease_generation = %s
                          AND lease_expires_at > clock_timestamp()
                        RETURNING job_id
                        """,
                        (now, Jsonb(result), now, job_id, worker_id, generation),
                    )
                    updated = cur.fetchone() is not None
                conn.commit()
                return updated
            except Exception:
                _safe_rollback(conn)
                raise

    def mark_job_retry_or_failed(
        self,
        *,
        job_id: str,
        error: str,
        error_class: str,
        backoff_seconds: float,
        worker_id: str,
        generation: int,
    ) -> str:
        """Move a job to ``retrying`` (transient, attempts left) or terminal DLQ ``failed``."""
        now = datetime.now(UTC)
        next_at = now + timedelta(seconds=max(0.1, backoff_seconds))
        clean_err = _sanitize_audit_text(error, 300)
        safe_cls = "permanent" if error_class == "permanent" else "transient"
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE background_jobs
                        SET status = CASE
                                WHEN %s = 'permanent' OR attempts >= max_attempts THEN 'failed'
                                ELSE 'retrying'
                            END,
                            available_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = %s,
                            error_class = %s,
                            completed_at = CASE
                                WHEN %s = 'permanent' OR attempts >= max_attempts THEN %s
                                ELSE completed_at
                            END,
                            updated_at = %s
                        WHERE job_id = %s AND status = 'running'
                          AND locked_by = %s AND lease_generation = %s
                          AND lease_expires_at > clock_timestamp()
                        RETURNING status
                        """,
                        (
                            safe_cls,
                            next_at,
                            clean_err,
                            safe_cls,
                            safe_cls,
                            now,
                            now,
                            job_id,
                            worker_id,
                            generation,
                        ),
                    )
                    row = cur.fetchone()
                conn.commit()
                return str(row["status"]) if row else "lease_lost"
            except Exception:
                _safe_rollback(conn)
                raise

    def reclaim_expired_jobs(self, limit: int = 50) -> list[dict[str, object]]:
        """Reset abandoned ``running`` jobs whose leases expired back to ``retrying`` (or ``failed``)."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        WITH expired AS (
                            SELECT job_id FROM background_jobs
                            WHERE status = 'running'
                              AND lease_expires_at IS NOT NULL
                              AND lease_expires_at <= %s
                            ORDER BY lease_expires_at ASC
                            LIMIT %s
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE background_jobs AS j
                        SET status = CASE WHEN j.attempts >= j.max_attempts THEN 'failed' ELSE 'retrying' END,
                            available_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = 'worker_lease_expired',
                            error_class = 'transient',
                            updated_at = %s
                        FROM expired
                        WHERE j.job_id = expired.job_id
                        RETURNING j.*
                        """,
                        (now, limit, now, now),
                    )
                    rows = cur.fetchall()
                conn.commit()
                return [dict(r) for r in rows]
            except Exception:
                _safe_rollback(conn)
                raise

    def claim_due_retry_jobs(
        self,
        *,
        worker_id: str,
        limit: int = 50,
        lease_seconds: int = 30,
    ) -> list[dict[str, object]]:
        """Atomically claim due ``retrying`` jobs and bump ``available_at`` to prevent publish storms."""
        now = datetime.now(UTC)
        next_avail = now + timedelta(seconds=max(5, lease_seconds))
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        WITH due AS (
                            SELECT job_id FROM background_jobs
                            WHERE status = 'retrying'
                              AND available_at <= %s
                            ORDER BY available_at ASC
                            LIMIT %s
                            FOR UPDATE SKIP LOCKED
                        )
                        UPDATE background_jobs AS j
                        SET available_at = %s,
                            locked_by = %s,
                            updated_at = %s
                        FROM due
                        WHERE j.job_id = due.job_id
                        RETURNING j.*
                        """,
                        (now, limit, next_avail, worker_id, now),
                    )
                    rows = cur.fetchall()
                conn.commit()
                return [dict(r) for r in rows]
            except Exception:
                _safe_rollback(conn)
                raise

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[dict[str, object]]:
        """Inspect background jobs newest-first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._pool.connection() as conn, conn.cursor() as cur:
            if status:
                cur.execute(
                    """
                    SELECT job_id, event_id, job_type, trace_id, status, attempts,
                           max_attempts, error_class, last_error, created_at, updated_at, completed_at
                    FROM background_jobs
                    WHERE status = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (status.lower(), safe_limit),
                )
            else:
                cur.execute(
                    """
                    SELECT job_id, event_id, job_type, trace_id, status, attempts,
                           max_attempts, error_class, last_error, created_at, updated_at, completed_at
                    FROM background_jobs
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                )
            rows = cur.fetchall()
            _safe_rollback(conn)
        return [
            {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dict(r).items()}
            for r in rows
        ]

    def retry_failed_job(
        self, job_id: str, operator_id: str, trace_id: str = ""
    ) -> dict[str, object]:
        """Operator-authorized DLQ retry resetting a ``failed`` job back to ``queued``."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT * FROM background_jobs WHERE job_id = %s FOR UPDATE",
                        (job_id,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise KeyError(f"Job not found: {job_id}")
                    if str(row["status"]) != "failed":
                        raise ValueError(
                            f"Job {job_id} is in status '{row['status']}', not 'failed'"
                        )
                    cur.execute(
                        """
                        UPDATE background_jobs
                        SET status = 'queued',
                            attempts = 0,
                            available_at = %s,
                            locked_by = NULL,
                            lease_expires_at = NULL,
                            last_error = NULL,
                            error_class = NULL,
                            completed_at = NULL,
                            updated_at = %s
                        WHERE job_id = %s
                        RETURNING job_id, event_id, job_type, trace_id, status, attempts, max_attempts, updated_at
                        """,
                        (now, now, job_id),
                    )
                    updated = cur.fetchone()
                    if row.get("event_id"):
                        cur.execute(
                            """
                            UPDATE outbox_events
                            SET status = 'PENDING',
                                attempts = 0,
                                next_attempt_at = %s,
                                locked_by = NULL,
                                lease_expires_at = NULL,
                                last_error = NULL,
                                published_at = NULL
                            WHERE event_id = %s
                            """,
                            (now, str(row["event_id"])),
                        )
                    payload = row.get("payload_json", {})
                    order_id = (
                        str(payload.get("order_id", "OPS")) if isinstance(payload, dict) else "OPS"
                    )
                    self._insert_audit_cur(
                        cur,
                        trace_id=trace_id or str(row.get("trace_id") or ""),
                        actor_type="operator",
                        actor_id=operator_id,
                        order_id=order_id,
                        operation_id=f"job_retry:{job_id}:{int(now.timestamp())}",
                        event_type="operator_job_retry",
                        amount_inr=0,
                        policy_clauses=[],
                        outcome="REQUEUED",
                        guardrail_flags=[],
                        metadata={"job_id": job_id, "job_type": str(row["job_type"])},
                    )
                conn.commit()
                if updated is None:
                    raise KeyError(f"Job not found after retry: {job_id}")
                return {
                    k: (v.isoformat() if isinstance(v, datetime) else v)
                    for k, v in dict(updated).items()
                }
            except Exception:
                _safe_rollback(conn)
                raise

    def get_notification_by_event(self, event_id: str) -> dict[str, object] | None:
        """Fetch notification delivery row for idempotent consumer checks."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM notification_deliveries WHERE event_id = %s",
                (event_id,),
            )
            row = cur.fetchone()
            _safe_rollback(conn)
        return dict(row) if row else None

    def mark_notification_delivered(
        self,
        *,
        event_id: str,
        adapter_name: str,
        provider_receipt_id: str,
    ) -> bool:
        """Mark notification ``delivered`` idempotently; returns ``False`` if already delivered."""
        now = datetime.now(UTC)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE notification_deliveries
                        SET status = 'delivered',
                            adapter_name = %s,
                            provider_receipt_id = %s,
                            attempts = attempts + 1,
                            last_error = NULL,
                            delivered_at = %s,
                            updated_at = %s
                        WHERE event_id = %s AND status <> 'delivered'
                        RETURNING delivery_id
                        """,
                        (adapter_name, provider_receipt_id, now, now, event_id),
                    )
                    updated = cur.fetchone() is not None
                conn.commit()
                return updated
            except Exception:
                _safe_rollback(conn)
                raise

    def mark_notification_attempt_failed(
        self,
        *,
        event_id: str,
        adapter_name: str,
        error: str,
        terminal: bool,
    ) -> None:
        """Record sanitized failure reason without rolling back committed credits."""
        now = datetime.now(UTC)
        status_val = "failed" if terminal else "queued"
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE notification_deliveries
                        SET status = CASE WHEN status = 'delivered' THEN 'delivered' ELSE %s END,
                            adapter_name = %s,
                            attempts = attempts + 1,
                            last_error = %s,
                            updated_at = %s
                        WHERE event_id = %s
                        """,
                        (status_val, adapter_name, _sanitize_audit_text(error, 300), now, event_id),
                    )
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise

    def list_notifications(
        self,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        """Inspect notification delivery records ordered newest-first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._pool.connection() as conn, conn.cursor() as cur:
            if status:
                cur.execute(
                    """
                    SELECT delivery_id, event_id, order_id, channel, action, adapter_name,
                           status, attempts, last_error, provider_receipt_id, sequence_no,
                           created_at, delivered_at
                    FROM notification_deliveries
                    WHERE status = %s
                    ORDER BY sequence_no DESC
                    LIMIT %s
                    """,
                    (status.lower(), safe_limit),
                )
            else:
                cur.execute(
                    """
                    SELECT delivery_id, event_id, order_id, channel, action, adapter_name,
                           status, attempts, last_error, provider_receipt_id, sequence_no,
                           created_at, delivered_at
                    FROM notification_deliveries
                    ORDER BY sequence_no DESC
                    LIMIT %s
                    """,
                    (safe_limit,),
                )
            rows = cur.fetchall()
            _safe_rollback(conn)
        return [
            {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dict(r).items()}
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Observability, Audit & Financial Invariant Queries
    # ------------------------------------------------------------------
    def check_financial_invariants(self) -> dict[str, int]:
        """Verify zero duplicate autonomous credits, zero negative credits, zero orphan operator credits."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS dup_orders FROM (
                    SELECT order_id FROM credit_ledger
                    WHERE action = 'ISSUE_CREDIT' AND credit_inr > 0
                    GROUP BY order_id
                    HAVING COUNT(*) > 1
                ) AS t
                """
            )
            dup_orders = int((cur.fetchone() or {"dup_orders": 0})["dup_orders"])
            cur.execute("SELECT COUNT(*) AS neg FROM credit_ledger WHERE credit_inr < 0")
            neg = int((cur.fetchone() or {"neg": 0})["neg"])
            cur.execute(
                """
                SELECT COUNT(*) AS orphan FROM credit_ledger c
                LEFT JOIN escalations e ON c.escalation_ticket_id = e.escalation_ticket_id
                WHERE c.action = 'OPERATOR_CREDIT' AND e.escalation_ticket_id IS NULL
                """
            )
            orphan = int((cur.fetchone() or {"orphan": 0})["orphan"])
            _safe_rollback(conn)
        return {
            "duplicate_autonomous_credit_orders": dup_orders,
            "negative_credit_rows": neg,
            "orphan_operator_credits": orphan,
        }

    def get_ops_snapshot(self) -> dict[str, object]:
        """Return measured operational counts (no placeholders, low-cardinality)."""
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM outbox_events GROUP BY status
                """
            )
            outbox_counts = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}
            cur.execute(
                """
                SELECT COALESCE(EXTRACT(EPOCH FROM (NOW() - MIN(created_at))), 0) AS oldest_s
                FROM outbox_events WHERE status = 'PENDING'
                """
            )
            oldest_age_s = round(float((cur.fetchone() or {"oldest_s": 0})["oldest_s"]), 2)
            cur.execute("SELECT status, COUNT(*) AS cnt FROM background_jobs GROUP BY status")
            job_counts = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}
            cur.execute(
                "SELECT COALESCE(SUM(GREATEST(attempts - 1, 0)), 0) AS retries FROM background_jobs"
            )
            total_retries = int((cur.fetchone() or {"retries": 0})["retries"])
            cur.execute(
                "SELECT status, COUNT(*) AS cnt FROM notification_deliveries GROUP BY status"
            )
            notif_counts = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}
            cur.execute(
                """
                SELECT COUNT(*) AS blocked FROM financial_audit_events
                WHERE outcome = 'DUPLICATE_BLOCKED'
                """
            )
            dup_blocks = int((cur.fetchone() or {"blocked": 0})["blocked"])
            cur.execute(
                """
                SELECT job_id, job_type, error_class, last_error, updated_at
                FROM background_jobs
                WHERE last_error IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT 10
                """
            )
            recent_errors = [
                {
                    "source": "background_job",
                    "id": str(r["job_id"]),
                    "type": str(r["job_type"]),
                    "error_class": str(r["error_class"] or ""),
                    "error": mask_pii(str(r["last_error"])),
                    "updated_at": r["updated_at"].isoformat()
                    if isinstance(r["updated_at"], datetime)
                    else str(r["updated_at"]),
                }
                for r in cur.fetchall()
            ]
            _safe_rollback(conn)

        invariants = self.check_financial_invariants()
        return {
            "backend": "postgres",
            "pool": self.get_pool_stats(),
            "outbox": {
                "counts": outbox_counts,
                "pending": outbox_counts.get("PENDING", 0),
                "oldest_pending_age_s": oldest_age_s,
            },
            "jobs": {
                "counts": job_counts,
                "pending": job_counts.get("queued", 0) + job_counts.get("retrying", 0),
                "running": job_counts.get("running", 0),
                "failed": job_counts.get("failed", 0),
                "total_retries": total_retries,
            },
            "notifications": notif_counts,
            "duplicate_credits_blocked": dup_blocks,
            "financial_invariants": invariants,
            "recent_errors": recent_errors,
        }

    def list_audit_events(
        self,
        *,
        order_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, object]]:
        """Read sanitized append-only financial audit events."""
        safe_limit = max(1, min(int(limit), 200))
        with self._pool.connection() as conn, conn.cursor() as cur:
            if order_id:
                cur.execute(
                    """
                    SELECT * FROM financial_audit_events
                    WHERE order_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (order_id, safe_limit),
                )
            else:
                cur.execute(
                    "SELECT * FROM financial_audit_events ORDER BY created_at DESC LIMIT %s",
                    (safe_limit,),
                )
            rows = cur.fetchall()
            _safe_rollback(conn)
        return [
            {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dict(r).items()}
            for r in rows
        ]

    def record_feedback(
        self,
        *,
        order_id: str,
        actor_id: str,
        rating: int,
        category: str,
        comment: str = "",
        trace_id: str = "",
        operation_id: str = "",
    ) -> dict[str, object]:
        """Persist sanitized operator/reviewer feedback for later quality review."""
        if not (1 <= int(rating) <= 5):
            raise ValueError("rating must be between 1 and 5")
        valid_categories = {
            "accuracy",
            "policy_grounding",
            "empathy",
            "credit_amount",
            "escalation",
            "safety",
            "other",
        }
        safe_category = category if category in valid_categories else "other"
        fid = f"FDB-{uuid.uuid4().hex[:12].upper()}"
        clean_comment = _sanitize_audit_text(comment, 500)
        with self._pool.connection() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO agent_feedback (
                            feedback_id, order_id, trace_id, operation_id,
                            actor_id, rating, category, comment
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING feedback_id, order_id, trace_id, operation_id,
                                  actor_id, rating, category, comment, created_at
                        """,
                        (
                            fid,
                            order_id,
                            trace_id,
                            operation_id,
                            actor_id,
                            int(rating),
                            safe_category,
                            clean_comment,
                        ),
                    )
                    row = cur.fetchone()
                conn.commit()
            except Exception:
                _safe_rollback(conn)
                raise
        if row is None:
            raise RuntimeError("Feedback insert did not return a row")
        return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dict(row).items()}

    def list_feedback(self, limit: int = 50) -> list[dict[str, object]]:
        """List recent feedback entries newest-first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT feedback_id, order_id, trace_id, operation_id,
                       actor_id, rating, category, comment, created_at
                FROM agent_feedback
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (safe_limit,),
            )
            rows = cur.fetchall()
            _safe_rollback(conn)
        return [
            {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in dict(r).items()}
            for r in rows
        ]
