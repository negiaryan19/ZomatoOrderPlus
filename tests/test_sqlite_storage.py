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
