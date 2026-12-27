-- OrderPulse Schema v3 (Operational Feedback Capture for Later Human/Quality Review)
-- Strictly additive; preserves v1 and v2 tables and checksums unchanged.

CREATE TABLE IF NOT EXISTS agent_feedback (
    feedback_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    trace_id TEXT NOT NULL DEFAULT '',
    operation_id TEXT NOT NULL DEFAULT '',
    actor_id TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
    category TEXT NOT NULL CHECK (
        category IN (
            'accuracy',
            'policy_grounding',
            'empathy',
            'credit_amount',
            'escalation',
            'safety',
            'other'
        )
    ),
    comment TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_feedback_created
    ON agent_feedback(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_feedback_order
    ON agent_feedback(order_id, created_at DESC);
