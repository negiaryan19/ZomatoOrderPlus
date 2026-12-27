-- OrderPulse Schema v1 (preceding baseline schema compatible with SQLite v2.0 layout)

CREATE TABLE IF NOT EXISTS credit_ledger (
    id BIGSERIAL PRIMARY KEY,
    ledger_id TEXT UNIQUE,
    operation_id TEXT UNIQUE,
    order_id TEXT NOT NULL,
    credit_inr INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL,
    payload_json JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_order_id ON credit_ledger(order_id);

CREATE TABLE IF NOT EXISTS escalations (
    escalation_ticket_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    action TEXT NOT NULL,
    clauses_json JSONB NOT NULL,
    reasoning TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolution_action TEXT,
    approved_credit_inr INTEGER NOT NULL DEFAULT 0,
    operator_id TEXT,
    operator_note TEXT
);

CREATE INDEX IF NOT EXISTS idx_escalations_status_ts
    ON escalations(status, created_at DESC);

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
