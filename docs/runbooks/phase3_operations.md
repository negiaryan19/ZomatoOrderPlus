# OrderPulse Phase 3 — Operations & Incident Response Runbook

## 1. Database Unavailable
- **Signal:** `GET /v1/health/ready` returns `HTTP 503` (`checks.database.ok == false`), `OrderPulseDatabaseUnavailable` fires.
- **Impact:** Financial resolutions fail closed (`500`/`503`) with zero partial commits. `GET /v1/health/live` stays `200`.
- **Actions:**
  1. Check PostgreSQL health (`pg_isready -d "$DATABASE_URL"` or `docker compose ps postgres`).
  2. Inspect `orderpulse_db_pool_in_use` / `orderpulse_db_pool_max` for pool exhaustion.
  3. Restore connectivity or restart PostgreSQL; verify `/v1/health/ready` flips back to `200`.
  4. Verify zero partial credits: check `GET /v1/ops/status` → `financial_invariants` must all be `0`.

## 2. Queue Backlog
- **Signal:** `orderpulse_outbox_backlog_count > 100` or `orderpulse_outbox_oldest_age_seconds > 120`.
- **Impact:** Credits remain safely committed in PostgreSQL; customer notifications are delayed until outbox drains.
- **Actions:**
  1. Confirm Redis broker readiness (`redis-cli -u "$REDIS_URL" ping` or `checks.broker.ok` in `/v1/health/ready`).
  2. Check `orderpulse-outbox` logs for `outbox_publish_failed` errors.
  3. Once Redis recovers, `orderpulse-outbox` automatically drains pending events; or run `orderpulse outbox --once` manually.

## 3. Worker Unavailable
- **Signal:** `OrderPulseWorkerUnavailableOrStalled` (`queued > 20` with zero completions in 5m).
- **Actions:**
  1. Check `orderpulse-worker` process/container status (`docker compose ps orderpulse-worker`).
  2. Restart workers (`docker compose up -d --scale orderpulse-worker=2 orderpulse-worker`).
  3. Expired DB leases (`job_lease_seconds=30`) and idle Redis stream entries (`XAUTOCLAIM`) automatically recover on restart.

## 4. Repeated Notification Failures
- **Signal:** `orderpulse_notifications_count{status="failed"} > 5` or elevated retries.
- **Impact:** **Committed credits are NEVER rolled back by notification failures.**
- **Actions:**
  1. Inspect failed DLQ jobs via operator-authenticated `GET /v1/ops/jobs?status=failed`.
  2. Inspect sanitized failure reasons via `GET /v1/ops/notifications?status=failed`.
  3. After fixing the adapter/downstream outage, retry each job via `POST /v1/ops/jobs/{job_id}/retry` (requires operator token; recorded in `financial_audit_events`).

## 5. Elevated Fallback or API Errors
- **Signal:** `5xx > 2%` or `orderpulse_agent_fallback_total` rate `> 25%`.
- **Actions:**
  1. Check structured JSON logs filtered by `trace_id` (`X-Trace-ID` header).
  2. Verify LLM provider reachability/credentials (remember: never log or paste secrets).
  3. Confirm deterministic fallback still enforces `₹0` leakage and valid SOP clause IDs.

## 6. Financial Invariant Violations (`severity: page`)
- **Signal:** `sum(orderpulse_invariant_violations_total) > 0` (`duplicate_autonomous_credit_orders`, `negative_credit_rows`, or `orphan_operator_credits`).
- **Actions:**
  1. Immediately halt autonomous credit writes (set `LEDGER_BACKEND` maintenance / stop API traffic) while preserving PostgreSQL WAL and backups.
  2. Query `credit_ledger` and `financial_audit_events` for affected `order_id` and `operation_id`.
  3. Do **not** delete rows from `credit_ledger` or `financial_audit_events`; resolve discrepancies only via explicit, audited operator adjustment tickets.
