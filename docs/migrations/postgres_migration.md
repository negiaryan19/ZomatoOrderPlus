# PostgreSQL Schema Migrations & SQLite Import Guide

## 1. Fresh Installation & Versioned Migrations

OrderPulse uses advisory-locked, checksum-verified SQL migrations in `orderpulse/persistence/migrations/`:
- `001_initial_schema.sql`: Preceding v1 baseline (`credit_ledger`, `escalations`, `schema_meta`).
- `002_phase3_reliability.sql`: Phase 3 hardening (exact integer `credit_inr`, `CHECK` constraints, FK `credit_ledger.escalation_ticket_id -> escalations`, partial unique index `uq_one_autonomous_credit_per_order`, `idempotent_operations`, `financial_audit_events`, `outbox_events`, `background_jobs`, `notification_deliveries`).

Apply migrations:
```bash
export DATABASE_URL="postgresql://orderpulse:<password>@localhost:5432/orderpulse"
orderpulse db migrate
```
Upgrade from v1 (`001` only) to v2 (`002`):
```bash
orderpulse db migrate --target-version 001   # baseline v1
orderpulse db migrate                        # upgrades cleanly to v2
```

## 2. Read-Only SQLite-to-PostgreSQL Import

The source SQLite file is opened **strictly read-only** (`mode=ro`) and is never modified.

```bash
# Step 1: Dry-run validation (zero writes to PostgreSQL)
orderpulse db import-sqlite --source artifacts/orderpulse.db --dest "$DATABASE_URL" --dry-run

# Step 2: Transactional import + post-import verification
orderpulse db import-sqlite --source artifacts/orderpulse.db --dest "$DATABASE_URL"

# Step 3: Repeat-run safety check (imports 0 duplicates, verifies matching totals)
orderpulse db import-sqlite --source artifacts/orderpulse.db --dest "$DATABASE_URL"
```

Safety guarantees:
- Validates exact integer non-negative INR values (rejects floats or negative balances).
- Imports `escalations` before `credit_ledger` to satisfy foreign key constraints.
- Detects conflicting records sharing `escalation_ticket_id`, `ledger_id`, or `operation_id` with mismatched `order_id`, `credit_inr`, `action`, or `status` — **aborts and rolls back the entire transaction**.
- Verifies row counts, total INR credited, and escalation status breakdowns before committing.

## 3. Rollback Limitations

- **Additive schema changes** (new tables/indexes in `002`) can be rolled back in emergencies only if no new Phase 3 records need preservation; otherwise restore from the latest `pg_dump` backup.
- **Destructive schema changes** (dropping columns/tables or tightening constraints on historical data) are **not automatically reversible** via down-migrations. Always take a `pg_dump -Fc` snapshot before deploying destructive DDL in production and test `pg_restore` into a temporary database first.

## 4. Actual Delivery & Concurrency Guarantees

- **Wallet Credits:** **At-most-once autonomous credit per order** enforced by PostgreSQL `pg_advisory_xact_lock`, `SELECT ... LIMIT 1`, and partial unique index `uq_one_autonomous_credit_per_order`.
- **Notifications (Outbox + Redis Streams):** **At-least-once broker delivery with idempotent local consumer deduplication** (`notification_deliveries.event_id UNIQUE`). External third-party notification providers are **not** claimed to be exactly-once unless the external provider natively supports durable idempotency keys.
