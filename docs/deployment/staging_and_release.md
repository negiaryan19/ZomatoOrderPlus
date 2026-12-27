# Staging Deployment, Backup/Restore, Release & Rollback Guide

> **Scope Notice:** No authorized cloud staging environment is currently configured in this repository (zero Cloud Run/Terraform/K8s manifests exist). Do **not** deploy publicly or provision billable infrastructure without explicit owner approval.

## 1. Reproducible Local Full-Stack Deployment

```bash
# API + PostgreSQL + Redis + migrate + outbox + worker + Streamlit UI
docker compose -f docker-compose.yml -f docker-compose.ui.yml up --build

# Scale to 2 durable workers:
docker compose -f docker-compose.yml -f docker-compose.ui.yml up -d --scale orderpulse-worker=2
```

## 2. Hardened Staging Deployment (`deploy/docker-compose.staging.yml`)

```bash
cp deploy/.env.staging.example deploy/.env.staging
# Populate strong secrets in deploy/.env.staging (never commit!)

# Validate rendered config first
docker compose --env-file deploy/.env.staging \
  -f docker-compose.yml -f deploy/docker-compose.staging.yml config -q

# Bring up behind your TLS-terminating reverse proxy (Nginx/Caddy/Cloud LB)
docker compose --env-file deploy/.env.staging \
  -f docker-compose.yml -f deploy/docker-compose.staging.yml up -d --build
```

Key staging hardening enforced by `deploy/docker-compose.staging.yml`:
- `APP_ENV=production`: API fails fast if `API_AUTH_TOKEN` is blank or equals the dev default token.
- `:?required` secret interpolation: refuses startup with missing Postgres/Redis/API credentials.
- PostgreSQL and Redis ports are **not** published to the host network; API binds to `127.0.0.1:8000` (put TLS reverse proxy in front).
- `orderpulse-worker` defaults to `2` replicas with bounded CPU/memory limits and rotating JSON logs.
- `NOTIFICATION_ADAPTER=local_recording` until a real notification vendor is explicitly approved and wired.

## 3. Release Checklist

1. Ensure CI (`OrderPulse CI/check`) is green on the release commit (incl. live PG17 + Redis7 integration tests).
2. Take a fresh `pg_dump -Fc` backup before applying migrations:
   ```bash
   pg_dump -Fc -f "backup_$(date -u +%Y%m%dT%H%M%SZ).dump" "$DATABASE_URL"
   ```
3. Run additive migrations (`orderpulse db migrate`). Never edit an already-applied `.sql` migration file (checksum validation will reject it).
4. Start/roll API, outbox, and worker containers; wait for `GET /v1/health/ready` → `HTTP 200` (`ready` or `degraded` only if optional broker/adapter intentionally disabled).
5. Run post-release smoke checks: `/v1/health/live`, `/v1/health/ready`, `/v1/ops/status` (with operator token), `/metrics` (confirm `orderpulse_invariant_violations_total == 0`).

## 4. Backup & Restore Drill Procedure

```bash
# Backup (custom compressed format)
pg_dump -Fc -f orderpulse_backup.dump "$DATABASE_URL"

# Restore into a separate temporary database to verify before trusting any backup
createdb orderpulse_restore_check
pg_restore --no-owner --dbname "$RESTORE_DATABASE_URL" orderpulse_backup.dump
psql "$RESTORE_DATABASE_URL" -c "SELECT action, COUNT(*), COALESCE(SUM(credit_inr),0) FROM credit_ledger GROUP BY action;"
```

*(Verified automatically against real PostgreSQL `17.12` in `tests/test_phase3_postgres_reliability.py`.)*

## 5. Rollback Procedure & Limitations

- **Application rollback:** Redeploy previous container image tag (`git checkout <prev-tag>` / `docker compose up -d`). Because migrations `001`→`002`→`003` are additive, previous Phase 3 images stay compatible across `002`→`003`.
- **Database rollback limitation:** Destructive schema changes (dropping columns/tables or tightening constraints on historical data) are **not** automatically reversible. Restore from the pre-release `pg_dump -Fc` snapshot into a verified database and swap `DATABASE_URL` atomically.
- **Financial safety rule:** Never delete rows from `credit_ledger` or `financial_audit_events`; correct billing errors only via explicit audited `OPERATOR_CREDIT` / adjustment tickets.

## 6. External Prerequisites Needed for Cloud Staging (e.g., Cloud Run / Managed PG)

To publish a real hosted staging environment later, the owner must provide:
1. **Cloud account & project ID** (e.g., GCP project with billing enabled for Cloud Run + Cloud SQL PostgreSQL 17 + Memorystore Redis, or an equivalent VM host).
2. **Secret Manager values / credentials** (`DATABASE_URL`, `REDIS_URL`, non-default `API_AUTH_TOKEN`, TLS domain, and optional LLM API key if real LLM responses are desired).
3. **Budget & approval** (typical minimal staging footprint: ~\$30–\$100/month depending on managed DB/Redis tier and always-on worker replicas).
4. **Notification vendor choice & approval** (if replacing `local_recording` with real email/SMS/push).
