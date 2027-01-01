"""Typed state definition for the LangGraph resolution agent."""

from typing import TypedDict


class AgentState(TypedDict, total=False):
    """Mutable workflow state carried across LangGraph agent nodes."""

    trace_id: str
    idempotency_key: str
    lease_token: str
    order_id: str
    customer_id: str
    channel: str
    customer_message: str
    language: str
    is_gold_member: bool
    order_value_inr: float
    refund_count_30d: float

    # Tool outputs populated concurrently in investigate/retrieve nodes
    risk_prediction: dict[str, object]
    timeline: dict[str, object]
    retrieved_clauses: list[dict[str, object]]

    # Guardrail & control-flow tracking
    guardrail_flags: list[str]
    injection_blocked: bool
    fallback_used: bool
    step_count: int
    max_steps: int
    tool_calls: list[dict[str, object]]
    tool_error: str

    # LLM telemetry & provenance
    provider_name: str
    model_name: str
    execution_mode: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    llm_latency_ms: float
    estimated_cost_usd: float
    failed_attempts: int
    proposed_action: str
    proposed_credit_inr: int

    # Final output structures
    decision: dict[str, object]
    action_result: dict[str, object]
    error: str
