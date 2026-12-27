-- OrderPulse Schema v2 (Phase 3 Production Reliability)
-- Adds strict financial invariants, distributed idempotency, append-only audit log,
-- transactional outbox, durable background jobs, and notification delivery tracking.

-- 1. Harden credit_ledger (integer INR, actor/action/FK, partial unique autonomous credit index)
ALTER TABLE credit_ledger
    ADD COLUMN IF NOT EXISTS customer_id TEXT,
    ADD COLUMN IF NOT EXISTS action TEXT NOT NULL DEFAULT 'ISSUE_CREDIT',
    ADD COLUMN IF NOT EXISTS escalation_ticket_id TEXT,
    ADD COLUMN IF NOT EXISTS actor_id TEXT NOT NULL DEFAULT 'system',
    ADD COLUMN IF NOT EXISTS policy_clauses_json JSONB NOT NULL DEFAULT '[]'::jsonb;

-- Backfill Phase 1/2 rows imported from v1 schema or SQLite
UPDATE credit_ledger
SET
    action = CASE
        WHEN COALESCE(payload_json->>'action', '') IN ('ISSUE_CREDIT', 'OPERATOR_CREDIT', 'ADJUSTMENT')
            THEN payload_json->>'action'
        WHEN COALESCE(operation_id, '') LIKE 'esc:%' THEN 'OPERATOR_CREDIT'
        ELSE 'ISSUE_CREDIT'
    END,
    customer_id = COALESCE(customer_id, NULLIF(payload_json->>'customer_id', '')),
    actor_id = COALESCE(NULLIF(payload_json->>'operator_id', ''), NULLIF(actor_id, ''), 'agent'),
    escalation_ticket_id = COALESCE(
        escalation_ticket_id,
        NULLIF(payload_json->>'escalation_ticket_id', '')
    ),
    policy_clauses_json = CASE
        WHEN jsonb_typeof(payload_json->'clauses') = 'array' THEN payload_json->'clauses'
        ELSE policy_clauses_json
    END
WHERE payload_json IS NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_credit_ledger_non_negative'
    ) THEN
        ALTER TABLE credit_ledger
            ADD CONSTRAINT chk_credit_ledger_non_negative CHECK (credit_inr >= 0);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_credit_ledger_action'
    ) THEN
        ALTER TABLE credit_ledger
            ADD CONSTRAINT chk_credit_ledger_action
            CHECK (action IN ('ISSUE_CREDIT', 'OPERATOR_CREDIT', 'ADJUSTMENT'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_credit_ledger_operator_fk_required'
    ) THEN
        ALTER TABLE credit_ledger
            ADD CONSTRAINT chk_credit_ledger_operator_fk_required
            CHECK (action <> 'OPERATOR_CREDIT' OR escalation_ticket_id IS NOT NULL);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_credit_ledger_escalation'
    ) THEN
        ALTER TABLE credit_ledger
            ADD CONSTRAINT fk_credit_ledger_escalation
            FOREIGN KEY (escalation_ticket_id)
            REFERENCES escalations(escalation_ticket_id)
            ON DELETE RESTRICT;
    END IF;
END $$;

-- Enforce at most ONE autonomous credit per order at the database constraint layer.
-- Explicit, separately authorized OPERATOR_CREDIT rows are keyed by unique esc:<ticket_id>.
CREATE UNIQUE INDEX IF NOT EXISTS uq_one_autonomous_credit_per_order
    ON credit_ledger(order_id)
    WHERE credit_inr > 0 AND action = 'ISSUE_CREDIT';

CREATE INDEX IF NOT EXISTS idx_credit_ledger_ts ON credit_ledger(ts DESC);

-- 2. Harden escalations lifecycle & monetary CHECK constraints
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_escalations_status'
    ) THEN
        ALTER TABLE escalations
            ADD CONSTRAINT chk_escalations_status
            CHECK (status IN ('PENDING', 'RESOLVED'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_escalations_credit_non_negative'
    ) THEN
        ALTER TABLE escalations
            ADD CONSTRAINT chk_escalations_credit_non_negative
            CHECK (approved_credit_inr >= 0);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_escalations_lifecycle'
    ) THEN
        ALTER TABLE escalations
            ADD CONSTRAINT chk_escalations_lifecycle
            CHECK (
                (status = 'PENDING' AND resolved_at IS NULL AND resolution_action IS NULL)
                OR (
                    status = 'RESOLVED'
                    AND resolved_at IS NOT NULL
                    AND resolution_action IN ('APPROVE_CREDIT', 'REJECT', 'DISMISS')
                )
            );
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_escalations_resolution_credit'
    ) THEN
        ALTER TABLE escalations
            ADD CONSTRAINT chk_escalations_resolution_credit
            CHECK (
                (resolution_action = 'APPROVE_CREDIT' AND approved_credit_inr > 0)
                OR (resolution_action IS DISTINCT FROM 'APPROVE_CREDIT' AND approved_credit_inr = 0)
            );
    END IF;
END $$;

-- 3. Distributed idempotent operations table (scoped key + canonical payload fingerprint + lease)
CREATE TABLE IF NOT EXISTS idempotent_operations (
    operation_scope TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    operation_id TEXT NOT NULL UNIQUE,
    order_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('IN_PROGRESS', 'COMPLETED', 'FAILED')),
    lease_expires_at TIMESTAMPTZ,
    response_json JSONB,
    error_detail TEXT,
    trace_id TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (operation_scope, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_idempotent_ops_order_id ON idempotent_operations(order_id);
CREATE INDEX IF NOT EXISTS idx_idempotent_ops_status_lease
    ON idempotent_operations(status, lease_expires_at);

-- 4. Append-only sanitized financial audit events
CREATE TABLE IF NOT EXISTS financial_audit_events (
    event_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    actor_type TEXT NOT NULL CHECK (actor_type IN ('customer', 'operator', 'agent', 'worker', 'system')),
    actor_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    amount_inr INTEGER NOT NULL DEFAULT 0 CHECK (amount_inr >= 0),
    policy_clauses_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    outcome TEXT NOT NULL,
    guardrail_flags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_financial_audit_order_ts
    ON financial_audit_events(order_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_financial_audit_op_id
    ON financial_audit_events(operation_id);

-- 5. Transactional outbox for durable asynchronous publication
CREATE TABLE IF NOT EXISTS outbox_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    aggregate_type TEXT NOT NULL,
    aggregate_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    trace_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'PUBLISHED', 'FAILED')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 5 CHECK (max_attempts >= 1),
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    locked_by TEXT,
    lease_expires_at TIMESTAMPTZ,
    last_error TEXT,
    published_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_outbox_pending_schedule
    ON outbox_events(status, next_attempt_at ASC, created_at ASC);

-- 6. Authoritative durable background jobs (mirrors Redis Streams delivery with leases & DLQ)
CREATE TABLE IF NOT EXISTS background_jobs (
    job_id TEXT PRIMARY KEY,
    event_id TEXT UNIQUE REFERENCES outbox_events(event_id) ON DELETE RESTRICT,
    job_type TEXT NOT NULL CHECK (job_type IN ('notification_delivery', 'eval_task')),
    payload_json JSONB NOT NULL,
    trace_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'retrying', 'succeeded', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 5 CHECK (max_attempts >= 1),
    timeout_seconds INTEGER NOT NULL DEFAULT 15 CHECK (timeout_seconds >= 1),
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    locked_by TEXT,
    lease_expires_at TIMESTAMPTZ,
    last_error TEXT,
    error_class TEXT CHECK (error_class IS NULL OR error_class IN ('transient', 'permanent')),
    result_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bg_jobs_status_avail
    ON background_jobs(status, available_at ASC);
CREATE INDEX IF NOT EXISTS idx_bg_jobs_lease
    ON background_jobs(status, lease_expires_at ASC);

-- 7. Notification delivery tracking (idempotent consumer by unique event_id, ordered per order)
CREATE TABLE IF NOT EXISTS notification_deliveries (
    delivery_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    order_id TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'chat',
    action TEXT NOT NULL,
    message_summary TEXT NOT NULL,
    adapter_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'delivered', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    last_error TEXT,
    provider_receipt_id TEXT,
    sequence_no BIGSERIAL NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_notifications_order_seq
    ON notification_deliveries(order_id, sequence_no ASC);
CREATE INDEX IF NOT EXISTS idx_notifications_status
    ON notification_deliveries(status, updated_at DESC);
