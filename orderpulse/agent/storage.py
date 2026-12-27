"""Thread-safe and multi-worker-safe SQLite repository for ledger & HITL escalation queue."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

from orderpulse.core.schemas import to_int


class LedgerRepository(Protocol):
    """Persistence contract for wallet credit ledger entries and HITL escalations."""

    def load_ledger(self) -> list[dict[str, object]]:
        """Load committed ledger entries ordered oldest-to-newest."""
        ...

    def append_ledger_entry(self, entry: dict[str, object]) -> bool:
        """Atomically persist one autonomous credit per order and operation."""
        ...

    def get_order_credit_total(self, order_id: str) -> int:
        """Return total committed INR wallet credit for ``order_id``."""
        ...

    def get_committed_entry(self, operation_id: str) -> dict[str, object] | None:
        """Return committed ledger payload for ``operation_id`` if present."""
        ...

    def import_legacy_entries_once(
        self,
        source_key: str,
        entries: list[dict[str, object]],
    ) -> int:
        """Import legacy ledger entries once under ``source_key`` in an atomic transaction."""
        ...

    def create_escalation(self, ticket: dict[str, object]) -> None:
        """Persist a new pending human escalation ticket."""
        ...

    def list_escalations(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        """List escalation tickets newest-first, optionally filtered by status."""
        ...

    def resolve_escalation(
        self,
        ticket_id: str,
        resolution_action: str,
        approved_credit_inr: int,
        operator_id: str,
        note: str,
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        """Atomically resolve a ``PENDING`` escalation and optionally commit a ledger credit."""
        ...


class SQLiteLedgerRepository:
    """WAL-mode SQLite implementation supporting safe concurrent multi-worker access."""

    def __init__(self, db_path: Path) -> None:
        """Initialize SQLite database file, WAL mode, busy timeout, and schema."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(db_path),
            timeout=30.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS credit_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ledger_id TEXT UNIQUE,
                    operation_id TEXT UNIQUE,
                    order_id TEXT NOT NULL,
                    credit_inr INTEGER NOT NULL DEFAULT 0,
                    ts TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_credit_ledger_order_id ON credit_ledger(order_id)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_ticket_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    clauses_json TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    resolution_action TEXT,
                    approved_credit_inr INTEGER NOT NULL DEFAULT 0,
                    operator_id TEXT,
                    operator_note TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_escalations_status_ts ON escalations(status, created_at DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL DEFAULT '',
                    operation_id TEXT NOT NULL DEFAULT '',
                    actor_id TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
                    category TEXT NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_feedback_created ON agent_feedback(created_at DESC)"
            )

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            self._conn.close()

    def load_ledger(self) -> list[dict[str, object]]:
        """Load committed ledger entries ordered by insertion sequence."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM credit_ledger ORDER BY id ASC"
            ).fetchall()
        records: list[dict[str, object]] = []
        for row in rows:
            parsed = json.loads(str(row["payload_json"]))
            if isinstance(parsed, dict):
                records.append(cast(dict[str, object], parsed))
        return records

    def append_ledger_entry(self, entry: dict[str, object]) -> bool:
        """Atomically insert a credit unless its operation or order was already credited."""
        ledger_id = entry.get("ledger_id")
        ledger_id_val = str(ledger_id) if isinstance(ledger_id, str) and ledger_id else None
        op_id = entry.get("operation_id")
        op_id_val = str(op_id) if isinstance(op_id, str) and op_id else None
        order_id = str(entry.get("order_id", ""))
        credit_inr = to_int(entry.get("credit_inr"), 0)
        ts = str(entry.get("ts") or datetime.now(UTC).isoformat())
        payload_json = json.dumps(entry, default=str)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                already_credited = self._conn.execute(
                    """
                    SELECT 1 FROM credit_ledger
                    WHERE order_id = ? AND credit_inr > 0
                    LIMIT 1
                    """,
                    (order_id,),
                ).fetchone()
                if credit_inr > 0 and already_credited is not None:
                    self._conn.execute("COMMIT")
                    return False
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO credit_ledger
                        (ledger_id, operation_id, order_id, credit_inr, ts, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (ledger_id_val, op_id_val, order_id, credit_inr, ts, payload_json),
                )
                self._conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_order_credit_total(self, order_id: str) -> int:
        """Sum committed wallet credits for ``order_id`` directly from SQLite."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(credit_inr), 0) AS total FROM credit_ledger WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def get_committed_entry(self, operation_id: str) -> dict[str, object] | None:
        """Fetch committed ledger payload for ``operation_id`` directly from SQLite."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM credit_ledger WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        if row is None:
            return None
        parsed = json.loads(str(row["payload_json"]))
        return cast(dict[str, object], parsed) if isinstance(parsed, dict) else None

    def import_legacy_entries_once(
        self,
        source_key: str,
        entries: list[dict[str, object]],
    ) -> int:
        """Atomically import legacy JSONL ledger rows once per ``source_key``."""
        if not entries:
            return 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                marker = self._conn.execute(
                    "SELECT value FROM schema_meta WHERE key = ?",
                    (source_key,),
                ).fetchone()
                if marker is not None:
                    self._conn.execute("COMMIT")
                    return 0
                imported = 0
                for entry in entries:
                    ledger_id = entry.get("ledger_id")
                    ledger_id_val = (
                        str(ledger_id) if isinstance(ledger_id, str) and ledger_id else None
                    )
                    op_id = entry.get("operation_id")
                    op_id_val = str(op_id) if isinstance(op_id, str) and op_id else None
                    cur = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO credit_ledger
                            (ledger_id, operation_id, order_id, credit_inr, ts, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ledger_id_val,
                            op_id_val,
                            str(entry.get("order_id", "")),
                            to_int(entry.get("credit_inr"), 0),
                            str(entry.get("ts") or datetime.now(UTC).isoformat()),
                            json.dumps(entry, default=str),
                        ),
                    )
                    if cur.rowcount > 0:
                        imported += 1
                self._conn.execute(
                    "INSERT INTO schema_meta (key, value) VALUES (?, ?)",
                    (source_key, datetime.now(UTC).isoformat()),
                )
                self._conn.execute("COMMIT")
                return imported
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_ticket(row: sqlite3.Row) -> dict[str, object]:
        clauses_raw = json.loads(str(row["clauses_json"]))
        clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
        return {
            "escalation_ticket_id": str(row["escalation_ticket_id"]),
            "order_id": str(row["order_id"]),
            "action": str(row["action"]),
            "clauses": clauses,
            "reasoning": str(row["reasoning"]),
            "status": str(row["status"]),
            "created_at": str(row["created_at"]),
            "ts": str(row["created_at"]),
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
        """Insert a pending human escalation record."""
        ticket_id = str(ticket["escalation_ticket_id"])
        order_id = str(ticket["order_id"])
        action = str(ticket.get("action", "ESCALATE"))
        clauses = ticket.get("clauses", [])
        clauses_json = json.dumps(clauses if isinstance(clauses, list) else [])
        reasoning = str(ticket.get("reasoning", ""))
        created_at = str(
            ticket.get("created_at") or ticket.get("ts") or datetime.now(UTC).isoformat()
        )

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO escalations
                        (escalation_ticket_id, order_id, action, clauses_json, reasoning, status, created_at)
                    VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (ticket_id, order_id, action, clauses_json, reasoning, created_at),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_escalations(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        """List escalation tickets newest-first with optional status filter."""
        safe_limit = max(1, min(int(limit), 500))
        with self._lock:
            if status:
                rows = self._conn.execute(
                    """
                    SELECT * FROM escalations
                    WHERE status = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (status.upper(), safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM escalations ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_ticket(r) for r in rows]

    def resolve_escalation(
        self,
        ticket_id: str,
        resolution_action: str,
        approved_credit_inr: int,
        operator_id: str,
        note: str,
    ) -> tuple[dict[str, object], dict[str, object] | None]:
        """Atomically transition a ``PENDING`` escalation to ``RESOLVED`` and commit approved credit."""
        now_iso = datetime.now(UTC).isoformat()
        ledger_entry: dict[str, object] | None = None

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM escalations WHERE escalation_ticket_id = ?",
                    (ticket_id,),
                ).fetchone()
                if existing is None:
                    self._conn.execute("ROLLBACK")
                    raise KeyError(f"Escalation ticket not found: {ticket_id}")
                if str(existing["status"]) != "PENDING":
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"Escalation ticket {ticket_id} is already resolved")

                cur = self._conn.execute(
                    """
                    UPDATE escalations
                    SET status = 'RESOLVED',
                        resolved_at = ?,
                        resolution_action = ?,
                        approved_credit_inr = ?,
                        operator_id = ?,
                        operator_note = ?
                    WHERE escalation_ticket_id = ? AND status = 'PENDING'
                    """,
                    (now_iso, resolution_action, approved_credit_inr, operator_id, note, ticket_id),
                )
                if cur.rowcount == 0:
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"Escalation ticket {ticket_id} is already resolved")

                if resolution_action == "APPROVE_CREDIT" and approved_credit_inr > 0:
                    ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
                    clauses_raw = json.loads(str(existing["clauses_json"]))
                    clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
                    ledger_entry = {
                        "ledger_id": ledger_id,
                        "operation_id": f"esc:{ticket_id}",
                        "escalation_ticket_id": ticket_id,
                        "order_id": str(existing["order_id"]),
                        "action": "OPERATOR_CREDIT",
                        "credit_inr": approved_credit_inr,
                        "clauses": clauses,
                        "operator_id": operator_id,
                        "reasoning_summary": note or f"Approved by {operator_id} via HITL queue",
                        "ts": now_iso,
                    }
                    self._conn.execute(
                        """
                        INSERT INTO credit_ledger
                            (ledger_id, operation_id, order_id, credit_inr, ts, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ledger_id,
                            str(ledger_entry["operation_id"]),
                            str(existing["order_id"]),
                            approved_credit_inr,
                            now_iso,
                            json.dumps(ledger_entry, default=str),
                        ),
                    )

                updated = self._conn.execute(
                    "SELECT * FROM escalations WHERE escalation_ticket_id = ?",
                    (ticket_id,),
                ).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

        if updated is None:
            raise KeyError(f"Escalation ticket not found after update: {ticket_id}")
        return self._row_to_ticket(updated), ledger_entry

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
        from orderpulse.core.logging import mask_pii

        if not (1 <= int(rating) <= 5):
            raise ValueError("rating must be between 1 and 5")
        fid = f"FDB-{uuid.uuid4().hex[:12].upper()}"
        now_iso = datetime.now(UTC).isoformat()
        clean_comment = mask_pii(comment).strip()[:500]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO agent_feedback (
                        feedback_id, order_id, trace_id, operation_id,
                        actor_id, rating, category, comment, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fid,
                        order_id,
                        trace_id,
                        operation_id,
                        actor_id,
                        int(rating),
                        category,
                        clean_comment,
                        now_iso,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {
            "feedback_id": fid,
            "order_id": order_id,
            "trace_id": trace_id,
            "operation_id": operation_id,
            "actor_id": actor_id,
            "rating": int(rating),
            "category": category,
            "comment": clean_comment,
            "created_at": now_iso,
        }

    def list_feedback(self, limit: int = 50) -> list[dict[str, object]]:
        """List recent feedback entries newest-first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_feedback ORDER BY created_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def read_recent_sqlite_ledger(db_path: Path, limit: int = 30) -> list[dict[str, object]]:
    """Read the latest ``limit`` ledger entries from SQLite without mutating the DB."""
    if not db_path.exists():
        return []
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        rows = conn.execute(
            "SELECT payload_json FROM credit_ledger ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out: list[dict[str, object]] = []
    for (payload_json,) in rows:
        try:
            parsed = json.loads(str(payload_json))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            out.append(cast(dict[str, object], parsed))
    return out
