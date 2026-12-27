# Phase 3 — Failure, Concurrency & Recovery Verification Report

> **Infrastructure:** Real **PostgreSQL `17.12`** + real **Redis `8.12.2`** (`tests/test_phase3_postgres_reliability.py` + multi-process script with `2` uvicorn API processes, `1` outbox publisher, and `2` workers). Zero mocks were used for database, broker, or backup/restore guarantees.

## 1. Failure & Recovery Matrix (12 Scenarios)

| # | Scenario | Verification Path | Expected & Observed Outcome | Financial Integrity |
| :- | :--- | :--- | :--- | :--- |
| 1 | Concurrent same-key requests across separate API processes | `6` concurrent POSTs split across `:8011` & `:8012` | Statuses **`[200, 409, 409, 409, 409, 409]`** (`Retry-After: 1` bounded conflict); mismatch payload on `:8012` returned **`409 Conflict`** | **1 credit, `₹0` dup** |
| 2 | Different keys competing concurrently on same order across APIs | `6` distinct keys split across `:8011` & `:8012` + 6-thread PG race | Credits returned **`[0, 0, 0, 0, 0, 39]`** (API) and **`[0, 0, 0, 0, 0, 90]`** (DB race); DB total matched exactly | **1 credit, `₹0` dup** |
| 3 | Duplicate job delivery (crash window between `XADD` & `PUBLISHED`) | Re-delivered `BrokerMessage` for already-succeeded/delivered `event_id` | Worker returned `skipped_already_handled`; `local_recording` adapter record count stayed `1` | **No duplicate side effect** |
| 4 | Worker termination (`SIGTERM`) & clean drain | `SIGTERM` sent to running `orderpulse worker` subprocess | Graceful exit code **`0`**, zero lost jobs/notifications | **Consistent** |
| 5 | Worker crash / abandoned job lease recovery | `background_jobs` row left `running` with expired `lease_expires_at` | `recover_and_dispatch_due()` reclaimed `1`, requeued `1`; healthy worker `w-2` completed it (`succeeded`) | **Recovered cleanly** |
| 6 | Database disconnect / crash before commit | `fail_before_commit_hook` raises inside `commit_resolution_bundle` tx | Full rollback: `0` ledger rows, `0` audit events, `0` outbox rows; expired `IN_PROGRESS` lease later reclaimed safely | **Zero partial state** |
| 7 | Database disconnect / lost response after commit | Replayed identical `(scope, key, fingerprint)` after commit on `:8012` | Returned committed result with `idempotent_operation_replayed`; `0` extra credit issued | **Zero extra credit** |
| 8 | Broker outage while outbox events accumulate | `OutboxPublisher` pointed at unreachable `redis://127.0.0.1:59999/0` | Publish failed cleanly, `outbox_events` remained `PENDING` (`1`), credit stayed committed (`₹70`) | **Credit preserved** |
| 9 | Outbox publication recovery after broker returns | Pointed `OutboxPublisher` back to live Redis `8.12.2` | Published pending event (`1`), worker drained and marked `delivered` | **Zero lost events** |
| 10 | Notification timeout / transient & permanent retry exhaustion | `_FlakyAdapter(fail_times=2, transient=True)` + `DisabledNotificationAdapter` | Transient retries hit `retrying` → `failed` (DLQ); permanent hit `failed` immediately. **Credits (`₹55`, `₹60`) stayed intact.** Operator `retry_failed_job()` requeued & delivered cleanly | **Credits intact, DLQ retryable** |
| 11 | Conflicting operator escalation resolutions | `4` concurrent threads resolving `ESC-RACE-1` | Exactly **`1` `OK`**, **`3` `CONFLICT`** (`ValueError`) via `FOR UPDATE` row lock | **1 operator credit** |
| 12 | Database migration integrity + `pg_dump`/`pg_restore` | `001` → `002` upgrade, tampered checksum rejection, SQLite read-only import/conflict rollback, `pg_dump -Fc` + `pg_restore` into temp DB | Upgrade idempotent; tampered checksum rejected; SQLite SHA-256 unchanged; restored temp DB matched `₹70` + `₹60`, `2` delivered notifications, `0` invariant violations | **Verified** |

## 2. Real Bug Caught & Fixed During Testing

- **Bug Found:** In `PostgresLedgerRepository.claim_or_replay_operation`, 8 concurrent threads racing on the same `(operation_scope, idempotency_key)` initially triggered `psycopg.errors.UniqueViolation` on the secondary unique constraint `idempotent_operations_operation_id_key` because `ON CONFLICT (operation_scope, idempotency_key) DO NOTHING` only catches the PK index.
- **Fix:** Added `SELECT pg_advisory_xact_lock(hashtext('idem:' || scope || ':' || key))` and broadened to `ON CONFLICT DO NOTHING` in [postgres.py](file:///Users/aryannegi/Desktop/ZomatoOrderPlus/orderpulse/persistence/postgres.py#L543-L561). Re-running the 8-thread race passed cleanly with `1 CLAIMED`, `7 IN_PROGRESS`.

## 3. Actual Delivery Guarantees

- **Autonomous wallet credits:** At-most-once per order enforced by PostgreSQL transaction lock + `uq_one_autonomous_credit_per_order` partial unique index.
- **Outbox & background jobs:** At-least-once broker delivery via Redis Streams with idempotent consumer deduplication (`notification_deliveries.event_id UNIQUE`, `background_jobs.status = 'succeeded'`).
- **External notification providers:** Not claimed exactly-once; only the `local_recording` verification adapter was exercised (zero real customer messages sent).
