"""Real PostgreSQL + Redis integration, concurrency, migration, recovery, and ops API tests."""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import shutil
import sqlite3
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from orderpulse.agent.storage import SQLiteLedgerRepository
from orderpulse.api.deps import AppContainer
from orderpulse.api.main import create_app
from orderpulse.config import Settings
from orderpulse.core.logging import mask_pii
from orderpulse.jobs.broker import BrokerMessage, RedisStreamBroker
from orderpulse.jobs.notifications import (
    DisabledNotificationAdapter,
    LocalRecordingNotificationAdapter,
    NotificationDeliveryError,
    NotificationReceipt,
)
from orderpulse.jobs.outbox import OutboxPublisher
from orderpulse.jobs.worker import JobWorker
from orderpulse.persistence.errors import (
    IdempotencyConflictError,
    MigrationConflictError,
    OperationInProgressError,
)
from orderpulse.persistence.importer import import_sqlite_to_postgres
from orderpulse.persistence.migrations import apply_postgres_migrations, get_schema_version
from orderpulse.persistence.postgres import (
    PostgresLedgerRepository,
    canonical_request_fingerprint,
)

PG_URL = os.environ.get("ORDERPULSE_TEST_POSTGRES_URL", "").strip()
REDIS_URL = os.environ.get("ORDERPULSE_TEST_REDIS_URL", "").strip()

pytestmark_pg = pytest.mark.skipif(not PG_URL, reason="ORDERPULSE_TEST_POSTGRES_URL not configured")
pytestmark_pg_redis = pytest.mark.skipif(
    not (PG_URL and REDIS_URL),
    reason="ORDERPULSE_TEST_POSTGRES_URL and ORDERPULSE_TEST_REDIS_URL required",
)


def _reset_public_schema(db_url: str) -> None:
    with psycopg.connect(db_url, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;")


def _find_pg_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        f"/opt/homebrew/opt/postgresql@17/bin/{name}",
        f"/opt/homebrew/opt/libpq/bin/{name}",
        f"/usr/bin/{name}",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def _sample_decision(action: str = "ISSUE_CREDIT", credit: int = 85) -> dict[str, object]:
    return {
        "action": action,
        "credit_inr": credit,
        "policy_clauses": ["CX-REF-2.3"],
        "customer_message": f"Sorry for the delay. We added ₹{credit} credit to your Zomato wallet.",
        "language": "en",
        "reasoning_summary": "Integration test policy-verified decision.",
    }


def test_mask_pii_redacts_secrets_and_dsn_passwords() -> None:
    """Verify sanitizer masks phones, emails, bearer tokens, API keys, and DSN passwords."""
    raw = (
        "Call 9876543210 or mail user@example.com with Bearer secret_token_123456 "
        "url=postgresql://orderpulse:supersecret@db:5432/op "
        "redis://default:rpass@redis:6379/0 key=sk-ant-api03-abcdefghijklmnop"
    )
    san = mask_pii(raw)
    assert "9876543210" not in san and "[PHONE]" in san
    assert "user@example.com" not in san and "[EMAIL]" in san
    assert "secret_token_123456" not in san and "[REDACTED]" in san
    assert "supersecret" not in san
    assert "rpass" not in san
    assert "sk-ant-api03-abcdefghijklmnop" not in san and "[API_KEY]" in san


@pytestmark_pg
def test_migrations_fresh_upgrade_checksum_and_constraints(tmp_path: Path) -> None:
    """Verify v1->v2 upgrade, checksum tamper rejection, and DB-level financial constraints."""
    _reset_public_schema(PG_URL)

    # 1. Apply v1 only and seed a legacy credit + escalation
    assert apply_postgres_migrations(PG_URL, target_version="001") == ["001"]
    assert get_schema_version(PG_URL) == "001"
    with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO escalations (escalation_ticket_id, order_id, action, clauses_json, reasoning, status, created_at, resolved_at, resolution_action, approved_credit_inr, operator_id, operator_note)
            VALUES ('ESC-V1-001', 'ZMT-BLR-20260615-000111', 'ESCALATE', '["ESC-1.1"]'::jsonb, 'v1 seed', 'RESOLVED', '2026-06-15T10:00:00+00:00', '2026-06-15T10:05:00+00:00', 'APPROVE_CREDIT', 120, 'ops-1', 'ok')
            """
        )
        cur.execute(
            """
            INSERT INTO credit_ledger (ledger_id, operation_id, order_id, credit_inr, ts, payload_json)
            VALUES ('LDG-V1-001', 'esc:ESC-V1-001', 'ZMT-BLR-20260615-000111', 120, '2026-06-15T10:05:00+00:00', '{"action":"OPERATOR_CREDIT","escalation_ticket_id":"ESC-V1-001","operator_id":"ops-1","clauses":["ESC-1.1"]}'::jsonb)
            """
        )

    # 2. Upgrade cleanly from v1 -> v2 -> v3
    assert apply_postgres_migrations(PG_URL) == ["002", "003", "004"]
    assert get_schema_version(PG_URL) == "004"
    # Re-run is a no-op
    assert apply_postgres_migrations(PG_URL) == []

    # 3. Checksum mismatch rejected
    tampered_dir = tmp_path / "migrations"
    tampered_dir.mkdir()
    orig_001 = Path("orderpulse/persistence/migrations/001_initial_schema.sql").read_text(
        encoding="utf-8"
    )
    (tampered_dir / "001_initial_schema.sql").write_text(
        orig_001 + "\n-- tampered\n", encoding="utf-8"
    )
    with pytest.raises(MigrationConflictError, match="checksum mismatch"):
        apply_postgres_migrations(PG_URL, migrations_dir=tampered_dir)

    # 4. DB constraints enforce financial invariants directly
    with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
        # Negative credit blocked
        with pytest.raises(psycopg.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO credit_ledger (ledger_id, order_id, action, credit_inr, ts, payload_json)
                VALUES ('LDG-NEG', 'ZMT-BLR-20260615-000222', 'ISSUE_CREDIT', -10, '2026-06-15T10:00:00+00:00', '{}'::jsonb)
                """
            )
        # Operator credit without escalation FK blocked
        with pytest.raises(psycopg.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO credit_ledger (ledger_id, order_id, action, credit_inr, escalation_ticket_id, ts, payload_json)
                VALUES ('LDG-ORPHAN', 'ZMT-BLR-20260615-000223', 'OPERATOR_CREDIT', 50, NULL, '2026-06-15T10:00:00+00:00', '{}'::jsonb)
                """
            )
        # Operator credit pointing to nonexistent ticket FK blocked
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            cur.execute(
                """
                INSERT INTO credit_ledger (ledger_id, order_id, action, credit_inr, escalation_ticket_id, ts, payload_json)
                VALUES ('LDG-BADFK', 'ZMT-BLR-20260615-000224', 'OPERATOR_CREDIT', 50, 'ESC-MISSING', '2026-06-15T10:00:00+00:00', '{}'::jsonb)
                """
            )
        # Duplicate autonomous ISSUE_CREDIT on same order blocked by partial unique index
        cur.execute(
            """
            INSERT INTO credit_ledger (ledger_id, operation_id, order_id, action, credit_inr, ts, payload_json)
            VALUES ('LDG-A1', 'op-a1', 'ZMT-BLR-20260615-000333', 'ISSUE_CREDIT', 75, '2026-06-15T10:00:00+00:00', '{}'::jsonb)
            """
        )
        with pytest.raises(psycopg.errors.UniqueViolation):
            cur.execute(
                """
                INSERT INTO credit_ledger (ledger_id, operation_id, order_id, action, credit_inr, ts, payload_json)
                VALUES ('LDG-A2', 'op-a2', 'ZMT-BLR-20260615-000333', 'ISSUE_CREDIT', 75, '2026-06-15T10:00:01+00:00', '{}'::jsonb)
                """
            )
        # Invalid escalation lifecycle transition (PENDING with resolved_at) blocked
        with pytest.raises(psycopg.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO escalations (escalation_ticket_id, order_id, action, clauses_json, reasoning, status, created_at, resolved_at, resolution_action, approved_credit_inr)
                VALUES ('ESC-BAD', 'ZMT-BLR-20260615-000444', 'ESCALATE', '[]'::jsonb, 'bad', 'PENDING', '2026-06-15T10:00:00+00:00', '2026-06-15T10:01:00+00:00', NULL, 0)
                """
            )


@pytestmark_pg
def test_sqlite_to_postgres_import_dry_run_idempotency_conflict_and_preservation(
    tmp_path: Path,
) -> None:
    """Verify read-only SQLite import, repeat-run safety, conflict rollback, and source preservation."""
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)

    sqlite_path = tmp_path / "source.db"
    sq = SQLiteLedgerRepository(sqlite_path)
    sq.append_ledger_entry(
        {
            "ledger_id": "LDG-IMP-1",
            "operation_id": "ZMT-DEL-20260615-000010:k1",
            "order_id": "ZMT-DEL-20260615-000010",
            "customer_id": "CUS-00000010",
            "action": "ISSUE_CREDIT",
            "credit_inr": 80,
            "clauses": ["CX-REF-2.3"],
            "ts": "2026-06-15T12:00:00+00:00",
        }
    )
    sq.create_escalation(
        {
            "escalation_ticket_id": "ESC-IMP-1",
            "order_id": "ZMT-DEL-20260615-000011",
            "action": "ESCALATE",
            "clauses": ["ESC-1.1"],
            "reasoning": "High value order",
            "created_at": "2026-06-15T12:05:00+00:00",
        }
    )
    sq.resolve_escalation("ESC-IMP-1", "APPROVE_CREDIT", 200, "ops-lead", "verified manually")
    sq.close()
    src_hash_before = hashlib.sha256(sqlite_path.read_bytes()).hexdigest()

    # 1. Dry-run writes nothing
    dry = import_sqlite_to_postgres(source_path=sqlite_path, database_url=PG_URL, dry_run=True)
    assert dry.dry_run is True and dry.ledger_source == 2 and dry.ledger_dest_total == 0
    assert dry.source_credit_total_inr == 280

    # 2. Real import succeeds and verifies totals
    imp = import_sqlite_to_postgres(source_path=sqlite_path, database_url=PG_URL, dry_run=False)
    assert imp.verified is True
    assert imp.ledger_imported == 2 and imp.dest_credit_total_inr == 280
    assert imp.escalations_imported == 1 and imp.dest_escalation_status_counts == {"RESOLVED": 1}

    # 3. Repeat run is idempotent (0 new rows)
    imp2 = import_sqlite_to_postgres(source_path=sqlite_path, database_url=PG_URL, dry_run=False)
    assert imp2.verified is True and imp2.ledger_imported == 0 and imp2.escalations_imported == 0

    # 4. Conflicting SQLite DB rolls back
    conflict_db = tmp_path / "conflict.db"
    shutil.copy2(sqlite_path, conflict_db)
    with sqlite3.connect(str(conflict_db)) as cconn:
        cconn.execute("UPDATE credit_ledger SET credit_inr = 99 WHERE ledger_id = 'LDG-IMP-1'")
    with pytest.raises(MigrationConflictError, match="Ledger conflict"):
        import_sqlite_to_postgres(source_path=conflict_db, database_url=PG_URL, dry_run=False)

    # 5. Source SQLite file completely unchanged
    assert hashlib.sha256(sqlite_path.read_bytes()).hexdigest() == src_hash_before


@pytestmark_pg
def test_concurrency_idempotency_leases_rollback_and_operator_race() -> None:
    """Verify scoped idempotency, concurrent races, crash rollback, expired lease reclaim, and operator races."""
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    repo = PostgresLedgerRepository(PG_URL, min_size=2, max_size=10)
    try:
        order_id = "ZMT-BLR-20260615-000500"
        cust_id = "CUS-00000500"
        fp1 = canonical_request_fingerprint(
            order_id=order_id, customer_id=cust_id, channel="chat", message="late 40 min"
        )
        fp2 = canonical_request_fingerprint(
            order_id=order_id, customer_id=cust_id, channel="chat", message="different payload"
        )

        # 1. Concurrent same key + same payload: exactly 1 acquires lease, others get OperationInProgressError
        def _try_claim(_i: int) -> str:
            try:
                res = repo.claim_or_replay_operation(
                    lease_token="test-attempt",
                    operation_scope=f"agent_resolve:{cust_id}",
                    idempotency_key="same-k",
                    operation_id=f"{order_id}:same-k",
                    order_id=order_id,
                    actor_id=cust_id,
                    request_fingerprint=fp1,
                    trace_id="tr_race",
                    lease_seconds=30,
                )
                return "CLAIMED" if res is None else "REPLAYED"
            except OperationInProgressError:
                return "IN_PROGRESS"

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outcomes = list(ex.map(_try_claim, range(8)))
        assert outcomes.count("CLAIMED") == 1
        assert outcomes.count("IN_PROGRESS") == 7

        # 2. Same key + different payload -> IdempotencyConflictError
        with pytest.raises(IdempotencyConflictError):
            repo.claim_or_replay_operation(
                lease_token="test-attempt",
                operation_scope=f"agent_resolve:{cust_id}",
                idempotency_key="same-k",
                operation_id=f"{order_id}:same-k",
                order_id=order_id,
                actor_id=cust_id,
                request_fingerprint=fp2,
                trace_id="tr_conflict",
            )

        # 3. Different customer scope isolates the exact same key string
        other_cust = "CUS-00000501"
        other_claim = repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{other_cust}",
            idempotency_key="same-k",
            operation_id="ZMT-BLR-20260615-000501:same-k",
            order_id="ZMT-BLR-20260615-000501",
            actor_id=other_cust,
            request_fingerprint=fp2,
            trace_id="tr_other",
        )
        assert other_claim is None

        # 4. Simulated crash / DB disconnect before commit rolls back EVERYTHING atomically
        def _boom() -> None:
            raise RuntimeError("simulated_crash_before_commit")

        with pytest.raises(RuntimeError, match="simulated_crash_before_commit"):
            repo.commit_resolution_bundle(
                lease_token="test-attempt",
                operation_scope=f"agent_resolve:{cust_id}",
                idempotency_key="same-k",
                operation_id=f"{order_id}:same-k",
                order_id=order_id,
                customer_id=cust_id,
                channel="chat",
                decision=_sample_decision("ISSUE_CREDIT", 85),
                guardrail_flags=[],
                trace_id="tr_crash",
                fail_before_commit_hook=_boom,
            )
        assert repo.get_order_credit_total(order_id) == 0
        assert repo.list_audit_events(order_id=order_id) == []
        assert repo.get_ops_snapshot()["outbox"]["pending"] == 0  # type: ignore[index]

        # 5. Expire lease (simulating crashed worker) and reclaim safely
        with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE idempotent_operations SET lease_expires_at = %s WHERE idempotency_key = 'same-k' AND operation_scope = %s",
                (datetime.now(UTC) - timedelta(seconds=5), f"agent_resolve:{cust_id}"),
            )
        reclaimed = repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="same-k",
            operation_id=f"{order_id}:same-k",
            order_id=order_id,
            actor_id=cust_id,
            request_fingerprint=fp1,
            trace_id="tr_reclaim",
        )
        assert reclaimed is None

        # Commit succeeds atomically (ledger + idempotency + audit + outbox)
        repo.commit_resolution_bundle(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="same-k",
            operation_id=f"{order_id}:same-k",
            order_id=order_id,
            customer_id=cust_id,
            channel="chat",
            decision=_sample_decision("ISSUE_CREDIT", 85),
            guardrail_flags=[],
            trace_id="tr_commit",
        )
        assert repo.get_order_credit_total(order_id) == 85

        # 6. Lost response after commit: replay returns committed result with zero extra credit
        replay = repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="same-k",
            operation_id=f"{order_id}:same-k",
            order_id=order_id,
            actor_id=cust_id,
            request_fingerprint=fp1,
            trace_id="tr_replay",
        )
        assert replay is not None
        assert replay["action_result"]["final_credit_inr"] == 85  # type: ignore[index]
        assert repo.get_order_credit_total(order_id) == 85

        # 7. Different keys competing concurrently for the same order -> exactly 1 autonomous credit
        race_order = "ZMT-BLR-20260615-000599"

        def _compete(idx: int) -> int:
            key = f"comp-{idx}"
            fp = canonical_request_fingerprint(
                order_id=race_order, customer_id=cust_id, channel="chat", message=f"late {idx}"
            )
            repo.claim_or_replay_operation(
                lease_token="test-attempt",
                operation_scope=f"agent_resolve:{cust_id}",
                idempotency_key=key,
                operation_id=f"{race_order}:{key}",
                order_id=race_order,
                actor_id=cust_id,
                request_fingerprint=fp,
                trace_id=f"tr_comp_{idx}",
            )
            _d, res = repo.commit_resolution_bundle(
                lease_token="test-attempt",
                operation_scope=f"agent_resolve:{cust_id}",
                idempotency_key=key,
                operation_id=f"{race_order}:{key}",
                order_id=race_order,
                customer_id=cust_id,
                channel="chat",
                decision=_sample_decision("ISSUE_CREDIT", 90),
                guardrail_flags=[],
                trace_id=f"tr_comp_{idx}",
            )
            return int(res["final_credit_inr"])  # type: ignore[arg-type]

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            credited = list(ex.map(_compete, range(6)))
        assert sorted(credited) == [0, 0, 0, 0, 0, 90]
        assert repo.get_order_credit_total(race_order) == 90

        # 8. Conflicting operator escalation resolutions: exactly 1 succeeds
        repo.create_escalation(
            {
                "escalation_ticket_id": "ESC-RACE-1",
                "order_id": race_order,
                "action": "ESCALATE",
                "clauses": ["ESC-1.1"],
                "reasoning": "high value race",
            }
        )

        def _op_resolve(op: str) -> str:
            try:
                repo.resolve_escalation("ESC-RACE-1", "APPROVE_CREDIT", 150, op, "race test")
                return "OK"
            except ValueError:
                return "CONFLICT"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            op_outcomes = list(ex.map(_op_resolve, ["op-1", "op-2", "op-3", "op-4"]))
        assert op_outcomes.count("OK") == 1
        assert op_outcomes.count("CONFLICT") == 3

        inv = repo.check_financial_invariants()
        assert inv == {
            "duplicate_autonomous_credit_orders": 0,
            "negative_credit_rows": 0,
            "orphan_operator_credits": 0,
        }
    finally:
        repo.close()


class _FlakyAdapter:
    name = "flaky_test"

    def __init__(self, fail_times: int, *, transient: bool = True) -> None:
        self.fail_times = fail_times
        self.transient = transient
        self.calls = 0

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def send(
        self,
        *,
        event_id: str,
        order_id: str,
        channel: str,
        action: str,
        message_summary: str,
        trace_id: str,
    ) -> NotificationReceipt:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise NotificationDeliveryError(
                f"Simulated failure #{self.calls} for {order_id}",
                transient=self.transient,
            )
        return NotificationReceipt(
            adapter_name=self.name,
            provider_receipt_id=f"FLK-{event_id[-6:]}",
            delivery_label="test_only",
        )


@pytestmark_pg_redis
def test_outbox_broker_outage_duplicate_delivery_lease_dlq_and_backup_restore(
    tmp_path: Path,
) -> None:
    """Exercise full PG + Redis outbox outage, duplicate delivery, crash lease recovery, DLQ retry, and pg_dump/pg_restore."""
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    stream_name = f"orderpulse:test:{uuid.uuid4().hex[:8]}"
    group_name = f"grp-{uuid.uuid4().hex[:6]}"
    repo = PostgresLedgerRepository(PG_URL, min_size=1, max_size=6)
    broker = RedisStreamBroker(REDIS_URL, stream_name=stream_name, consumer_group=group_name)
    bad_broker = RedisStreamBroker(
        "redis://127.0.0.1:59999/0",
        stream_name=stream_name,
        consumer_group=group_name,
        socket_timeout_s=0.3,
        socket_connect_timeout_s=0.3,
    )
    adapter = LocalRecordingNotificationAdapter(tmp_path / "local_notif.jsonl")

    try:
        # 1. Commit credit + outbox event
        order_id = "ZMT-BLR-20260615-000701"
        cust_id = "CUS-00000701"
        fp = canonical_request_fingerprint(
            order_id=order_id, customer_id=cust_id, channel="chat", message="delayed 35 min"
        )
        repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="outbox-k1",
            operation_id=f"{order_id}:outbox-k1",
            order_id=order_id,
            actor_id=cust_id,
            request_fingerprint=fp,
            trace_id="tr_outbox",
        )
        repo.commit_resolution_bundle(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="outbox-k1",
            operation_id=f"{order_id}:outbox-k1",
            order_id=order_id,
            customer_id=cust_id,
            channel="chat",
            decision=_sample_decision("ISSUE_CREDIT", 70),
            guardrail_flags=[],
            trace_id="tr_outbox",
        )

        # 2. Broker outage: outbox accumulates PENDING while credit stays safely committed
        failing_pub = OutboxPublisher(repo, bad_broker, publisher_id="pub-down")
        out_stats = failing_pub.publish_once()
        assert out_stats == {"claimed": 1, "published": 0, "failed": 1}
        assert repo.get_order_credit_total(order_id) == 70
        assert repo.get_ops_snapshot()["outbox"]["pending"] == 1  # type: ignore[index]

        # Make retry immediately eligible and recover publication once Redis is reachable
        with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("UPDATE outbox_events SET next_attempt_at = NOW() - INTERVAL '1 second'")
        pub = OutboxPublisher(repo, broker, publisher_id="pub-ok")
        assert pub.publish_once()["published"] == 1

        # 3. Worker delivers notification idempotently AND tolerates duplicate broker delivery
        worker = JobWorker(repo, broker, adapter, worker_id="w-1", lease_seconds=5)
        try:
            assert worker.run_once(block_ms=200, count=5) == 1
            assert len(adapter.records) == 1
            # Simulate publisher crash window: duplicate stream message for already-delivered event
            notifs = repo.list_notifications()
            assert notifs[0]["status"] == "delivered"
            jobs = repo.list_jobs()
            assert jobs[0]["status"] == "succeeded"
            dup_msg = BrokerMessage(
                stream_id="999999-0",
                event_id=str(notifs[0]["event_id"]),
                job_id=str(jobs[0]["job_id"]),
                job_type="notification_delivery",
                trace_id="tr_dup",
                payload={"order_id": order_id, "message_summary": "dup"},
            )
            assert worker.process_message(dup_msg) == "skipped_already_handled"
            assert len(adapter.records) == 1
        finally:
            worker.close()

        # 4. Worker crash / expired lease recovery + permanent failure DLQ + operator retry
        eval_job_id = repo.enqueue_eval_job(payload={"suite": "invariant_check"}, max_attempts=2)
        assert pub.publish_once()["published"] == 1
        with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE background_jobs
                SET status = 'running', attempts = 1, locked_by = 'dead-worker',
                    lease_expires_at = NOW() - INTERVAL '10 seconds'
                WHERE job_id = %s
                """,
                (eval_job_id,),
            )
        worker2 = JobWorker(repo, broker, adapter, worker_id="w-2", lease_seconds=5)
        try:
            rec = worker2.recover_and_dispatch_due()
            assert rec["expired_reclaimed"] == 1 and rec["due_requeued"] == 1
            assert worker2.run_once(block_ms=200, count=5) >= 1
            eval_row = next(j for j in repo.list_jobs() if j["job_id"] == eval_job_id)
            assert eval_row["status"] == "succeeded"
        finally:
            worker2.close()

        # 5. Notification failure -> DLQ 'failed' WITHOUT rolling back credit, then operator retry -> delivered!
        order2 = "ZMT-BLR-20260615-000702"
        fp2 = canonical_request_fingerprint(
            order_id=order2, customer_id=cust_id, channel="chat", message="cold food 45 min"
        )
        repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="dlq-k2",
            operation_id=f"{order2}:dlq-k2",
            order_id=order2,
            actor_id=cust_id,
            request_fingerprint=fp2,
            trace_id="tr_dlq",
        )
        repo.commit_resolution_bundle(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cust_id}",
            idempotency_key="dlq-k2",
            operation_id=f"{order2}:dlq-k2",
            order_id=order2,
            customer_id=cust_id,
            channel="chat",
            decision=_sample_decision("ISSUE_CREDIT", 60),
            guardrail_flags=[],
            trace_id="tr_dlq",
        )
        assert pub.publish_once()["published"] == 1
        perm_worker = JobWorker(repo, broker, DisabledNotificationAdapter(), worker_id="w-dlq")
        try:
            assert perm_worker.run_once(block_ms=200, count=5) == 1
        finally:
            perm_worker.close()

        # Credit stays intact despite terminal notification failure!
        assert repo.get_order_credit_total(order2) == 60
        failed_jobs = repo.list_jobs(status="failed")
        assert len(failed_jobs) == 1
        failed_job_id = str(failed_jobs[0]["job_id"])

        # Operator retries failed DLQ job -> local recording adapter succeeds
        retried = repo.retry_failed_job(failed_job_id, operator_id="ops-sre", trace_id="tr_retry")
        assert retried["status"] == "queued"
        assert pub.publish_once()["published"] == 1
        recovery_worker = JobWorker(repo, broker, adapter, worker_id="w-recover")
        try:
            assert recovery_worker.run_once(block_ms=200, count=5) == 1
        finally:
            recovery_worker.close()
        assert (
            next(j for j in repo.list_jobs() if j["job_id"] == failed_job_id)["status"]
            == "succeeded"
        )

        # 6. Real pg_dump / pg_restore into a separate temporary database
        pg_dump = _find_pg_tool("pg_dump")
        pg_restore = _find_pg_tool("pg_restore")
        if pg_dump and pg_restore:
            dump_file = tmp_path / "orderpulse_backup.dump"
            restore_db_name = f"op_restore_{uuid.uuid4().hex[:8]}"
            admin_url = PG_URL.rsplit("/", 1)[0] + "/postgres"
            restore_url = PG_URL.rsplit("/", 1)[0] + f"/{restore_db_name}"
            subprocess.run(
                [pg_dump, "-Fc", "-f", str(dump_file), PG_URL],
                check=True,
                capture_output=True,
            )
            with psycopg.connect(admin_url, autocommit=True) as aconn, aconn.cursor() as acur:
                acur.execute(f'CREATE DATABASE "{restore_db_name}"')
            try:
                subprocess.run(
                    [pg_restore, "--no-owner", "--dbname", restore_url, str(dump_file)],
                    check=True,
                    capture_output=True,
                )
                r_repo = PostgresLedgerRepository(restore_url, min_size=1, max_size=2)
                try:
                    assert r_repo.get_order_credit_total(order_id) == 70
                    assert r_repo.get_order_credit_total(order2) == 60
                    assert r_repo.check_financial_invariants() == {
                        "duplicate_autonomous_credit_orders": 0,
                        "negative_credit_rows": 0,
                        "orphan_operator_credits": 0,
                    }
                    assert len(r_repo.list_notifications(status="delivered")) == 2
                finally:
                    r_repo.close()
            finally:
                with psycopg.connect(admin_url, autocommit=True) as aconn, aconn.cursor() as acur:
                    acur.execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                        (restore_db_name,),
                    )
                    acur.execute(f'DROP DATABASE IF EXISTS "{restore_db_name}"')
    finally:
        bad_broker.close()
        broker.close()
        repo.close()


@pytestmark_pg
def test_api_health_readiness_degraded_and_ops_endpoints_auth() -> None:
    """Verify /v1/health/live, /v1/health/ready (503 vs 200 degraded), and /v1/ops/* auth."""
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    repo = PostgresLedgerRepository(PG_URL, min_size=1, max_size=4)
    down_broker = RedisStreamBroker(
        "redis://127.0.0.1:59999/0", socket_timeout_s=0.2, socket_connect_timeout_s=0.2
    )

    from types import SimpleNamespace

    import pandas as pd

    from orderpulse.agent.tools import OrderStore

    store = OrderStore(features_df=pd.DataFrame(), storage=repo, allow_synthetic_orders=True)
    cfg = Settings(
        ledger_backend="postgres",
        database_url=PG_URL,
        api_auth_token="test-op-token-xyz",
    )
    fake_bundle = SimpleNamespace(version="v2")
    fake_pred = SimpleNamespace(bundle=fake_bundle)
    fake_ret = SimpleNamespace(known_clause_ids={"CX-REF-2.3"})
    container: Any = AppContainer(
        settings=cfg,
        started_at=0.0,
        predictor=fake_pred,  # type: ignore[arg-type]
        retriever=fake_ret,  # type: ignore[arg-type]
        store=store,
        llm_client=SimpleNamespace(),  # type: ignore[arg-type]
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        broker=down_broker,
        notification_adapter=DisabledNotificationAdapter(),
    )
    app = create_app(container=container)
    try:
        with TestClient(app) as client:
            assert client.get("/v1/health/live").status_code == 200
            # Optional broker + notification outage keeps DB-healthy API serving with 'degraded'
            ready = client.get("/v1/health/ready")
            assert ready.status_code == 200
            assert ready.json()["status"] == "degraded"
            assert ready.json()["checks"]["database"]["ok"] is True
            assert ready.json()["checks"]["broker"]["ok"] is False

            # /v1/ops/* requires operator token
            assert client.get("/v1/ops/status").status_code == 401
            assert (
                client.get("/v1/ops/status", headers={"Authorization": "Bearer wrong"}).status_code
                == 403
            )
            ok_ops = client.get(
                "/v1/ops/status",
                headers={"Authorization": "Bearer test-op-token-xyz"},
            )
            assert ok_ops.status_code == 200
            assert ok_ops.json()["backend"] == "postgres"
            assert (
                client.get(
                    "/v1/ops/jobs", headers={"Authorization": "Bearer test-op-token-xyz"}
                ).status_code
                == 200
            )
            assert (
                client.get(
                    "/v1/ops/notifications", headers={"Authorization": "Bearer test-op-token-xyz"}
                ).status_code
                == 200
            )
            assert (
                client.get(
                    "/v1/ops/audit", headers={"Authorization": "Bearer test-op-token-xyz"}
                ).status_code
                == 200
            )
            # Feedback capture requires operator token, masks PII, and persists in PostgreSQL
            assert client.post("/v1/ops/feedback", json={}).status_code == 401
            fb_post = client.post(
                "/v1/ops/feedback",
                json={
                    "order_id": "ZMT-BLR-20260615-000901",
                    "actor_id": "ops-reviewer-1",
                    "rating": 5,
                    "category": "policy_grounding",
                    "comment": "Good grounding, call 9876543210 if follow-up needed",
                },
                headers={"Authorization": "Bearer test-op-token-xyz"},
            )
            assert fb_post.status_code == 200
            fb_body = fb_post.json()
            assert "9876543210" not in fb_body["comment"] and "[PHONE]" in fb_body["comment"]
            fb_list = client.get(
                "/v1/ops/feedback", headers={"Authorization": "Bearer test-op-token-xyz"}
            )
            assert fb_list.status_code == 200 and fb_list.json()["total"] == 1

            # Prometheus metrics contain low-cardinality Phase 3 gauges without PII labels
            metrics_text = client.get("/metrics").text
            assert "orderpulse_outbox_backlog_count" in metrics_text
            assert "orderpulse_invariant_violations_total" in metrics_text
            assert "order_id=" not in metrics_text and "customer_id=" not in metrics_text

            # Simulated required DB outage returns HTTP 503 on /v1/health/ready while /live stays 200
            orig_ping = repo.ping
            repo.ping = lambda timeout_s=2.0: (False, "ConnectionError")  # type: ignore[method-assign]
            try:
                assert client.get("/v1/health/live").status_code == 200
                down_ready = client.get("/v1/health/ready")
                assert down_ready.status_code == 503
                assert down_ready.json()["status"] == "not_ready"
            finally:
                repo.ping = orig_ping  # type: ignore[method-assign]
    finally:
        down_broker.close()


@pytestmark_pg_redis
def test_transient_notification_retry_exhaustion_and_recovery(tmp_path: Path) -> None:
    """Verify transient adapter timeouts exhaust max_attempts into DLQ without rolling back credit."""
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    stream_name = f"orderpulse:flaky:{uuid.uuid4().hex[:8]}"
    group_name = f"grp-{uuid.uuid4().hex[:6]}"
    repo = PostgresLedgerRepository(PG_URL, min_size=1, max_size=4)
    broker = RedisStreamBroker(REDIS_URL, stream_name=stream_name, consumer_group=group_name)
    flaky = _FlakyAdapter(fail_times=2, transient=True)
    pub = OutboxPublisher(repo, broker, publisher_id="pub-flaky")
    worker = JobWorker(repo, broker, flaky, worker_id="w-flaky", lease_seconds=5)
    try:
        oid = "ZMT-BLR-20260615-000801"
        cid = "CUS-00000801"
        fp = canonical_request_fingerprint(
            order_id=oid, customer_id=cid, channel="chat", message="delayed order 35 min"
        )
        repo.claim_or_replay_operation(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cid}",
            idempotency_key="flaky-k1",
            operation_id=f"{oid}:flaky-k1",
            order_id=oid,
            actor_id=cid,
            request_fingerprint=fp,
            trace_id="tr_flaky",
        )
        repo.commit_resolution_bundle(
            lease_token="test-attempt",
            operation_scope=f"agent_resolve:{cid}",
            idempotency_key="flaky-k1",
            operation_id=f"{oid}:flaky-k1",
            order_id=oid,
            customer_id=cid,
            channel="chat",
            decision=_sample_decision("ISSUE_CREDIT", 55),
            guardrail_flags=[],
            trace_id="tr_flaky",
        )
        with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("UPDATE background_jobs SET max_attempts = 2")
        assert pub.publish_once()["published"] == 1

        # Attempt 1: transient error -> retrying (credit stays 55)
        assert worker.run_once(block_ms=200, count=5) == 1
        job_row = repo.list_jobs()[0]
        assert job_row["status"] == "retrying" and job_row["error_class"] == "transient"
        assert repo.get_order_credit_total(oid) == 55

        # Attempt 2: make due, transient failure exhausts max_attempts -> DLQ failed
        with psycopg.connect(PG_URL, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("UPDATE background_jobs SET available_at = NOW() - INTERVAL '1 second'")
        worker.recover_and_dispatch_due()
        assert worker.run_once(block_ms=200, count=5) == 1
        job_row = repo.list_jobs()[0]
        assert job_row["status"] == "failed" and job_row["error_class"] == "transient"
        assert repo.list_notifications()[0]["status"] == "failed"
        assert repo.get_order_credit_total(oid) == 55

        # Operator retry succeeds on call #3 via same adapter
        repo.retry_failed_job(str(job_row["job_id"]), operator_id="ops-sre", trace_id="tr_flaky_r")
        assert pub.publish_once()["published"] == 1
        assert worker.run_once(block_ms=200, count=5) == 1
        assert repo.list_jobs()[0]["status"] == "succeeded"
        assert repo.list_notifications()[0]["status"] == "delivered"
        assert flaky.calls == 3
    finally:
        worker.close()
        broker.close()
        repo.close()


def test_sqlite_feedback_parity_and_dashboard_7_tabs_smoke(tmp_path: Path) -> None:
    """Verify SQLite feedback capture PII redaction and Streamlit AppTest renders all 7 tabs cleanly."""
    from streamlit.testing.v1 import AppTest

    sq = SQLiteLedgerRepository(tmp_path / "fb.db")
    try:
        rec = sq.record_feedback(
            order_id="ZMT-BLR-20260615-000999",
            actor_id="qa-user",
            rating=4,
            category="empathy",
            comment="Helpful reply; customer wrote mail test@example.com",
        )
        assert "test@example.com" not in str(rec["comment"]) and "[EMAIL]" in str(rec["comment"])
        rows = sq.list_feedback(limit=10)
        assert len(rows) == 1 and rows[0]["feedback_id"] == rec["feedback_id"]
    finally:
        sq.close()

    at = AppTest.from_file(str(Path("dashboard/app.py").resolve())).run(timeout=25)
    assert len(at.exception) == 0
    tab_labels = [t.label for t in at.tabs]
    assert "Phase 2: LLM & Eval Suite" in tab_labels
    assert "Phase 3: Production Ops" in tab_labels
    assert "Human Review Workspace" in tab_labels
    assert len(tab_labels) == 8


@pytestmark_pg
def test_pool_recovers_after_terminated_backend_and_safe_rollback() -> None:
    """Verify pool check_connection evicts killed backends and _safe_rollback ignores dead sockets."""
    from orderpulse.persistence.postgres import _safe_rollback

    class _DeadConn:
        closed = True
        broken = False

        def rollback(self) -> None:
            raise AssertionError("rollback must not be called on closed connection")

    _safe_rollback(_DeadConn())  # type: ignore[arg-type]

    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    repo = PostgresLedgerRepository(PG_URL, min_size=1, max_size=2)
    try:
        assert repo.ping() == (True, "ok")
        # Forcefully terminate all other sessions to simulate PostgreSQL restart/failover
        with psycopg.connect(PG_URL, autocommit=True) as admin, admin.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = current_database() AND pid <> pg_backend_pid()"
            )
        # Next repository operation must transparently reconnect via check_connection
        job_id = repo.enqueue_eval_job(payload={"suite": "invariant_check"}, max_attempts=1)
        assert job_id.startswith("JOB-")
        assert repo.ping() == (True, "ok")
    finally:
        repo.close()


def test_worker_startup_survives_transient_broker_outage() -> None:
    """Verify JobWorker.run_forever retries ensure_group inside its loop instead of crashing."""
    from unittest.mock import MagicMock

    class _FlakyStartBroker:
        def __init__(self) -> None:
            self.ensure_calls = 0

        def ensure_group(self) -> None:
            self.ensure_calls += 1
            if self.ensure_calls == 1:
                raise ConnectionError("redis temporarily unreachable")

        def ping(self, timeout_s: float = 1.5) -> tuple[bool, str]:
            return True, "ok"

        def publish(self, **kwargs: object) -> str:
            return "1-0"

        def consume(
            self, *, consumer_name: str, count: int = 10, block_ms: int = 500
        ) -> list[BrokerMessage]:
            return []

        def claim_stale(
            self, *, consumer_name: str, min_idle_ms: int = 30_000, count: int = 10
        ) -> list[BrokerMessage]:
            return []

        def ack(self, stream_id: str) -> None:
            return None

        def close(self) -> None:
            return None

    fake_repo = MagicMock()
    fake_repo.reclaim_expired_jobs.return_value = []
    fake_repo.claim_due_retry_jobs.return_value = []
    broker = _FlakyStartBroker()
    worker = JobWorker(
        fake_repo, broker, LocalRecordingNotificationAdapter(), worker_id="w-flaky-start"
    )
    orig_consume = broker.consume

    def _consume_then_stop(
        *, consumer_name: str, count: int = 10, block_ms: int = 500
    ) -> list[BrokerMessage]:
        worker.stop()
        return orig_consume(consumer_name=consumer_name, count=count, block_ms=block_ms)

    broker.consume = _consume_then_stop  # type: ignore[method-assign]
    worker.run_forever()
    assert broker.ensure_calls == 2


@pytestmark_pg
def test_expired_operation_cannot_commit_or_release_replacement() -> None:
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    repo = PostgresLedgerRepository(PG_URL)
    common = dict(
        operation_scope="scope", idempotency_key="key", operation_id="order:key", order_id="order"
    )
    try:

        def claim(token: str) -> None:
            repo.claim_or_replay_operation(
                **common,
                actor_id="customer",
                request_fingerprint="fp",
                trace_id="same-trace",
                lease_token=token,
            )

        def commit(token: str) -> None:
            repo.commit_resolution_bundle(
                **common,
                customer_id="customer",
                channel="chat",
                decision=_sample_decision("ESCALATE", 0),
                guardrail_flags=[],
                trace_id="same-trace",
                lease_token=token,
            )

        claim("old")
        with psycopg.connect(PG_URL, autocommit=True) as conn:
            conn.execute(
                "UPDATE idempotent_operations SET lease_expires_at = NOW() - INTERVAL '1 second'"
            )
        with pytest.raises(OperationInProgressError):
            commit("old")
        claim("new")
        repo.release_failed_operation(
            operation_scope="scope", idempotency_key="key", error_detail="stale", lease_token="old"
        )
        with pytest.raises(OperationInProgressError):
            commit("old")
        commit("new")
        with pytest.raises(OperationInProgressError):
            commit("old")
        with pytest.raises(OperationInProgressError):
            commit("new")
        with psycopg.connect(PG_URL) as conn:
            assert conn.execute("SELECT count(*) FROM escalations").fetchone()[0] == 1
            assert conn.execute("SELECT count(*) FROM outbox_events").fetchone()[0] == 1
            assert (
                conn.execute("SELECT status FROM idempotent_operations").fetchone()[0]
                == "COMPLETED"
            )
    finally:
        repo.close()


@pytestmark_pg
def test_old_job_attempt_cannot_overwrite_or_renew_reclaimed_job() -> None:
    _reset_public_schema(PG_URL)
    apply_postgres_migrations(PG_URL)
    repo = PostgresLedgerRepository(PG_URL)
    try:
        job_id = repo.enqueue_eval_job(payload={"suite": "status"})
        assert repo.claim_job(job_id=job_id, worker_id="same-worker") is not None
        assert repo.claim_job(job_id=job_id, worker_id="same-worker") is None
        with psycopg.connect(PG_URL, autocommit=True) as conn:
            conn.execute(
                "UPDATE background_jobs SET lease_expires_at = NOW() - INTERVAL '1 second'"
            )
        assert repo.claim_job(job_id=job_id, worker_id="same-worker") is not None
        assert not repo.renew_job_lease(
            job_id, worker_id="same-worker", generation=1, lease_seconds=30
        )
        assert not repo.mark_job_succeeded(job_id, {}, worker_id="same-worker", generation=1)
        assert repo.mark_job_succeeded(
            job_id, {"winner": True}, worker_id="same-worker", generation=2
        )
        assert (
            repo.mark_job_retry_or_failed(
                job_id=job_id,
                error="late error",
                error_class="transient",
                backoff_seconds=1,
                worker_id="same-worker",
                generation=1,
            )
            == "lease_lost"
        )
        assert repo.list_jobs()[0]["status"] == "succeeded"
        # Manual DLQ retry resets attempts, but must not reuse an old fence.
        reset_job = repo.enqueue_eval_job(payload={"suite": "status"})
        assert repo.claim_job(job_id=reset_job, worker_id="same-worker") is not None
        assert (
            repo.mark_job_retry_or_failed(
                job_id=reset_job,
                error="permanent",
                error_class="permanent",
                backoff_seconds=1,
                worker_id="same-worker",
                generation=1,
            )
            == "failed"
        )
        repo.retry_failed_job(reset_job, operator_id="operator")
        replacement = repo.claim_job(job_id=reset_job, worker_id="same-worker")
        assert replacement is not None and replacement["attempts"] == 1
        assert replacement["lease_generation"] == 2
        assert not repo.mark_job_succeeded(reset_job, {}, worker_id="same-worker", generation=1)
        assert repo.mark_job_succeeded(reset_job, {}, worker_id="same-worker", generation=2)
    finally:
        repo.close()


def test_execution_budget_does_not_retry_a_running_thread() -> None:
    import time
    from unittest.mock import Mock

    repo = Mock()
    repo.renew_job_lease.return_value = True
    worker = JobWorker(repo, Mock(), LocalRecordingNotificationAdapter(), lease_seconds=1)
    actions = []

    def slow_action() -> dict[str, object]:
        time.sleep(0.4)
        actions.append("completed")
        return {"done": True}

    try:
        result = worker._run_with_timeout(slow_action, 0.01, job_id="job", generation=1)
        assert result == {"done": True}
        assert actions == ["completed"]
        repo.renew_job_lease.assert_called_once()
        repo.mark_job_retry_or_failed.assert_not_called()
    finally:
        worker.close()
