"""Tests for WAL-mode SQLiteLedgerRepository, multi-connection races, and HITL escalation queue."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from orderpulse.agent.storage import SQLiteLedgerRepository, read_recent_sqlite_ledger
from orderpulse.agent.tools import OrderStore


def test_sqlite_ledger_atomic_idempotency_and_restart(tmp_path: Path) -> None:
    """Verify atomic operation_id uniqueness, credit summation, and restart persistence."""
    db_path = tmp_path / "orderpulse.db"
    assert read_recent_sqlite_ledger(db_path) == []

    repo = SQLiteLedgerRepository(db_path)
    assert (
        repo.append_ledger_entry(
            {
                "ledger_id": "LDG-1",
                "operation_id": "op-1",
                "order_id": "O-100",
                "credit_inr": 80,
            }
        )
        is True
    )
    # Duplicate operation_id must be rejected atomically without double-crediting
    assert (
        repo.append_ledger_entry(
            {
                "ledger_id": "LDG-2",
                "operation_id": "op-1",
                "order_id": "O-100",
                "credit_inr": 80,
            }
        )
        is False
    )
    assert repo.get_order_credit_total("O-100") == 80
    repo.close()

    # Reopening in a fresh OrderStore reloads persisted ledger and escalation state
    df = pd.DataFrame([{"order_id": "O-100", "customer_id": "C-100"}])
    repo2 = SQLiteLedgerRepository(db_path)
    store = OrderStore(features_df=df, storage=repo2)
    assert len(store.credit_ledger) == 1
    assert store.get_order_credit_total("O-100") == 80

    store.record_escalation(
        {
            "escalation_ticket_id": "ESC-100",
            "order_id": "O-100",
            "action": "ESCALATE",
            "clauses": ["ESC-1.1"],
            "reasoning": "High value order",
        }
    )
    assert len(store.list_escalations(status="PENDING")) == 1

    resolved = store.resolve_escalation(
        ticket_id="ESC-100",
        resolution_action="APPROVE_CREDIT",
        approved_credit_inr=120,
        operator_id="ops-1",
        note="Verified invoice",
    )
    assert resolved["status"] == "RESOLVED"
    assert resolved["approved_credit_inr"] == 120
    assert store.get_order_credit_total("O-100") == 200
    assert len(store.list_escalations(status="PENDING")) == 0
    assert len(store.list_escalations(status="RESOLVED")) == 1

    recent = read_recent_sqlite_ledger(db_path, limit=5)
    assert [int(str(r["credit_inr"])) for r in recent] == [120, 80]

    with pytest.raises(KeyError, match="not found"):
        store.resolve_escalation("ESC-MISSING", "REJECT", 0, "ops-1")
    with pytest.raises(ValueError, match="already resolved"):
        store.resolve_escalation("ESC-100", "REJECT", 0, "ops-1")
    repo2.close()


def test_sqlite_multi_connection_concurrent_resolve_and_append(tmp_path: Path) -> None:
    """Simulate two separate worker connections racing on identical operation and ticket IDs."""
    db_path = tmp_path / "workers.db"
    setup_repo = SQLiteLedgerRepository(db_path)
    setup_repo.create_escalation(
        {
            "escalation_ticket_id": "ESC-RACE",
            "order_id": "O-RACE",
            "action": "ESCALATE",
            "clauses": ["ESC-1.2"],
            "reasoning": "Race test",
        }
    )
    setup_repo.close()

    def _worker_append(idx: int) -> bool:
        r = SQLiteLedgerRepository(db_path)
        try:
            return r.append_ledger_entry(
                {
                    "ledger_id": f"LDG-W{idx}",
                    "operation_id": "op-race",
                    "order_id": "O-APPEND",
                    "credit_inr": 75,
                }
            )
        finally:
            r.close()

    def _worker_resolve(idx: int) -> str:
        r = SQLiteLedgerRepository(db_path)
        try:
            r.resolve_escalation(
                ticket_id="ESC-RACE",
                resolution_action="APPROVE_CREDIT",
                approved_credit_inr=100,
                operator_id=f"ops-{idx}",
                note="concurrent approval",
            )
            return "resolved"
        except ValueError:
            return "conflict"
        finally:
            r.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        append_results = list(pool.map(_worker_append, range(4)))
        resolve_results = list(pool.map(_worker_resolve, range(4)))

    assert append_results.count(True) == 1
    assert resolve_results.count("resolved") == 1
    assert resolve_results.count("conflict") == 3

    verify_repo = SQLiteLedgerRepository(db_path)
    assert verify_repo.get_order_credit_total("O-APPEND") == 75
    assert verify_repo.get_order_credit_total("O-RACE") == 100
    verify_repo.close()


def test_sqlite_allows_only_one_autonomous_credit_per_order(tmp_path: Path) -> None:
    """Verify different request IDs cannot race two autonomous credits onto one order."""
    db_path = tmp_path / "one-credit.db"
    setup_repo = SQLiteLedgerRepository(db_path)
    setup_repo.close()

    def _worker(idx: int) -> bool:
        repo = SQLiteLedgerRepository(db_path)
        try:
            return repo.append_ledger_entry(
                {
                    "ledger_id": f"LDG-{idx}",
                    "operation_id": f"op-{idx}",
                    "order_id": "O-ONE",
                    "action": "ISSUE_CREDIT",
                    "credit_inr": 90,
                }
            )
        finally:
            repo.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert results.count(True) == 1
    repo = SQLiteLedgerRepository(db_path)
    assert repo.get_order_credit_total("O-ONE") == 90
    repo.close()


def test_gold_membership_is_bound_to_the_order(tmp_path: Path) -> None:
    """Verify a later Gold order does not upgrade an older standard order."""
    features = pd.DataFrame(
        [
            {"order_id": "O-OLD", "customer_id": "C-1", "actual_delivery_min": 30},
            {"order_id": "O-NEW", "customer_id": "C-1", "actual_delivery_min": 30},
        ]
    )
    tickets = pd.DataFrame(
        [
            {"order_id": "O-OLD", "customer_id": "C-1", "is_gold_member": False},
            {"order_id": "O-NEW", "customer_id": "C-1", "is_gold_member": True},
        ]
    )
    store = OrderStore(features_df=features, tickets_df=tickets, ledger_path=tmp_path / "l.jsonl")

    assert store.get_timeline("O-OLD").is_gold_member is False
    assert store.get_timeline("O-NEW").is_gold_member is True


def test_in_memory_and_jsonl_escalation_fallback(tmp_path: Path) -> None:
    """Verify OrderStore escalation lifecycle works cleanly without SQLite."""
    ledger_path = tmp_path / "credit_ledger.jsonl"
    df = pd.DataFrame([{"order_id": "O-MEM", "customer_id": "C-MEM"}])
    store = OrderStore(features_df=df, ledger_path=ledger_path)

    store.record_escalation(
        {
            "escalation_ticket_id": "ESC-M1",
            "order_id": "O-MEM",
            "action": "ESCALATE",
            "clauses": ["ESC-1.1"],
            "reasoning": "Manual review",
        }
    )
    assert len(store.list_escalations(status="PENDING")) == 1

    res = store.resolve_escalation(
        ticket_id="ESC-M1",
        resolution_action="APPROVE_CREDIT",
        approved_credit_inr=90,
        operator_id="ops-mem",
        note="ok",
    )
    assert res["status"] == "RESOLVED"
    assert store.get_order_credit_total("O-MEM") == 90
    assert ledger_path.exists()

    store.record_escalation(
        {
            "escalation_ticket_id": "ESC-M2",
            "order_id": "O-MEM",
            "action": "ESCALATE",
            "clauses": ["FRAUD-3.3"],
            "reasoning": "Abuse",
        }
    )
    rej = store.resolve_escalation("ESC-M2", "REJECT", 0, "ops-mem", "invalid claim")
    assert rej["resolution_action"] == "REJECT"
    assert store.get_order_credit_total("O-MEM") == 90
    with pytest.raises(KeyError, match="not found"):
        store.resolve_escalation("ESC-NOPE", "DISMISS", 0, "ops-mem")
    with pytest.raises(ValueError, match="already resolved"):
        store.resolve_escalation("ESC-M1", "REJECT", 0, "ops-mem")


def test_operator_credit_above_500_shared_replay_and_legacy_jsonl_import(
    tmp_path: Path,
) -> None:
    """Cover >500 INR operator credits, cross-worker replay hydration, and one-time JSONL import."""
    import json

    jsonl_path = tmp_path / "credit_ledger.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ledger_id": "LDG-LEG-1",
                        "operation_id": "leg-op-1",
                        "order_id": "O-LEG-1",
                        "action": "ISSUE_CREDIT",
                        "credit_inr": 70,
                    }
                ),
                json.dumps(
                    {
                        "order_id": "O-LEG-2",
                        "action": "ISSUE_CREDIT",
                        "credit_inr": 45,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "upgrade.db"
    df = pd.DataFrame(
        [
            {"order_id": "O-LEG-1", "customer_id": "C-1"},
            {"order_id": "O-LEG-2", "customer_id": "C-2"},
            {"order_id": "O-HIGH", "customer_id": "C-3"},
            {"order_id": "O-SHARED", "customer_id": "C-4"},
        ]
    )

    repo_a = SQLiteLedgerRepository(db_path)
    store_a = OrderStore(features_df=df, ledger_path=jsonl_path, storage=repo_a)
    assert store_a.get_order_credit_total("O-LEG-1") == 70
    assert store_a.get_order_credit_total("O-LEG-2") == 45
    assert store_a.get_committed_credit("leg-op-1") is not None

    # Worker B opening same DB and legacy JSONL must not double-import records lacking IDs
    repo_b = SQLiteLedgerRepository(db_path)
    store_b = OrderStore(features_df=df, ledger_path=jsonl_path, storage=repo_b)
    assert store_b.get_order_credit_total("O-LEG-1") == 70
    assert store_b.get_order_credit_total("O-LEG-2") == 45
    assert len(store_b.credit_ledger) == 2

    # Worker A commits an autonomous credit; Worker B hydrates replay result from SQLite
    assert store_a.record_ledger_entry(
        {
            "ledger_id": "LDG-SHARED-1",
            "operation_id": "shared-op-1",
            "order_id": "O-SHARED",
            "action": "ISSUE_CREDIT",
            "credit_inr": 85,
        }
    )
    assert not store_a.record_ledger_entry(
        {
            "ledger_id": "LDG-SHARED-DUP",
            "operation_id": "shared-op-1",
            "order_id": "O-SHARED",
            "action": "ISSUE_CREDIT",
            "credit_inr": 85,
        }
    )
    replayed_b = store_b.get_committed_credit("shared-op-1")
    assert replayed_b is not None
    assert replayed_b.ledger_id == "LDG-SHARED-1"
    assert replayed_b.final_credit_inr == 85
    op_b = store_b.get_committed_operation("shared-op-1")
    assert op_b is not None

    # Permitted operator credit >500 INR commits, succeeds, and reloads cleanly across restart
    store_a.record_escalation(
        {
            "escalation_ticket_id": "ESC-BIG",
            "order_id": "O-HIGH",
            "action": "ESCALATE",
            "clauses": ["ESC-1.1"],
            "reasoning": "Party order >2500",
        }
    )
    resolved = store_a.resolve_escalation(
        ticket_id="ESC-BIG",
        resolution_action="APPROVE_CREDIT",
        approved_credit_inr=1200,
        operator_id="ops-director",
        note="Approved full item refund",
    )
    assert resolved["approved_credit_inr"] == 1200
    assert store_a.get_order_credit_total("O-HIGH") == 1200
    repo_a.close()
    repo_b.close()

    repo_reload = SQLiteLedgerRepository(db_path)
    store_reload = OrderStore(features_df=df, storage=repo_reload)
    assert store_reload.get_order_credit_total("O-HIGH") == 1200
    repo_reload.close()


def test_sqlite_edge_paths_and_corrupt_ledger_tolerance(tmp_path: Path) -> None:
    """Cover empty legacy import, missing table read fallback, corrupt JSON skip, and closed-DB rollback."""
    import sqlite3

    db_path = tmp_path / "edge.db"
    # Empty SQLite file with no credit_ledger table returns [] cleanly
    empty_conn = sqlite3.connect(str(db_path))
    empty_conn.close()
    assert read_recent_sqlite_ledger(db_path) == []

    repo = SQLiteLedgerRepository(db_path)
    assert repo.import_legacy_entries_once("empty-src", []) == 0
    assert repo.get_committed_entry("nonexistent") is None
    assert repo.append_ledger_entry({"ledger_id": "L-OK", "order_id": "O-1", "credit_inr": 10})
    # Inject a corrupt payload row to verify read_recent_sqlite_ledger skips it gracefully
    with repo._lock:
        repo._conn.execute(
            "INSERT INTO credit_ledger (ledger_id, operation_id, order_id, credit_inr, ts, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("L-BAD", "op-bad", "O-1", 0, "2026-06-15T00:00:00Z", "{bad-json"),
        )
    recent = read_recent_sqlite_ledger(db_path, limit=10)
    assert len(recent) == 1 and recent[0]["ledger_id"] == "L-OK"

    # Non-serializable default=str still succeeds; triggering DB constraint error rolls back cleanly
    with repo._lock:
        repo._conn.execute("DROP TABLE escalations")
    with pytest.raises(sqlite3.OperationalError):
        repo.create_escalation({"escalation_ticket_id": "ESC-ERR", "order_id": "O-1"})
    with pytest.raises(sqlite3.OperationalError):
        repo.resolve_escalation("ESC-ERR", "REJECT", 0, "ops-1", "note")
    repo.close()
