"""Frozen Pydantic v2 request and response schemas for OrderPulse FastAPI endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orderpulse.core.schemas import PolicyChunk


class RiskScoreRequest(BaseModel):
    """Request body for ``POST /v1/risk/score``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")
    restaurant_id: str = "unknown"
    zone_id: str = "unknown"
    rider_id: str = "unknown"
    order_placed_at: datetime
    distance_km: float = Field(ge=0.0, le=100.0)
    city: str = "Bengaluru"
    city_type: Literal["Metropolitan", "Urban", "Semi-Urban", "unknown"] = "Metropolitan"
    weather: str = "Sunny"
    traffic_density: Literal["Low", "Medium", "High", "Jam", "unknown"] = "Medium"
    vehicle_type: str = "motorcycle"
    is_festival: bool = False
    multiple_deliveries: int = Field(default=0, ge=0, le=3)
    order_value_inr: float = Field(default=380.0, ge=0.0)
    kitchen_note: str = ""


class RiskScoreResponse(BaseModel):
    """Response body for ``POST /v1/risk/score``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str
    latency_ms: float = Field(ge=0.0)
    delay_interval_low: float | None = None
    delay_interval_high: float | None = None
    delay_interval_coverage: float | None = Field(default=None, gt=0.0, le=1.0)


class AgentResolveRequest(BaseModel):
    """Request body for ``POST /v1/agent/resolve`` and ``/v1/agent/resolve/stream``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")
    customer_id: str = Field(pattern=r"^CUS-\d{8}$")
    channel: Literal["chat", "proactive", "voice", "email"] = "chat"
    message: str = Field(default="", max_length=2000)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AgentResolveResponse(BaseModel):
    """Response body for ``POST /v1/agent/resolve``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(ge=0, le=500)
    policy_clauses: list[str]
    customer_message: str
    escalated: bool
    guardrail_flags: list[str]
    trace_id: str
    latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Response body for ``GET /v1/health``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"]
    model_version: str
    policy_clauses: int
    uptime_s: float
    llm_backend: str = "unknown"


class ErrorResponse(BaseModel):
    """Structured API error payload correlated with ``trace_id``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    detail: str
    trace_id: str


class BatchRiskScoreRequest(BaseModel):
    """Request body for ``POST /v1/risk/score/batch``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    orders: list[RiskScoreRequest] = Field(min_length=1, max_length=64)


class BatchRiskScoreResponse(BaseModel):
    """Response body for ``POST /v1/risk/score/batch``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    results: list[RiskScoreResponse]
    latency_ms: float = Field(ge=0.0)


class PolicySearchRequest(BaseModel):
    """Request body for ``POST /v1/policy/search``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"] | None = None
    is_gold: bool = False


class PolicySearchResponse(BaseModel):
    """Response body for ``POST /v1/policy/search``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clauses: list[PolicyChunk]
    latency_ms: float = Field(ge=0.0)


class EscalationTicketResponse(BaseModel):
    """Representation of a human-in-the-loop escalation ticket."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    escalation_ticket_id: str
    order_id: str
    action: str
    clauses: list[str]
    reasoning: str
    status: Literal["PENDING", "RESOLVED"]
    created_at: str
    resolved_at: str | None = None
    resolution_action: str | None = None
    approved_credit_inr: int = 0
    operator_id: str | None = None
    operator_note: str | None = None


class EscalationListResponse(BaseModel):
    """Response body for ``GET /v1/escalations``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tickets: list[EscalationTicketResponse]
    total: int


class EscalationResolveRequest(BaseModel):
    """Request body for ``POST /v1/escalations/{ticket_id}/resolve``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resolution_action: Literal["APPROVE_CREDIT", "REJECT", "DISMISS"]
    approved_credit_inr: int = Field(default=0, ge=0, le=5000)
    operator_id: str = Field(min_length=2, max_length=64)
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _validate_credit_for_action(self) -> "EscalationResolveRequest":
        if self.resolution_action == "APPROVE_CREDIT" and self.approved_credit_inr <= 0:
            raise ValueError("APPROVE_CREDIT requires approved_credit_inr > 0")
        if self.resolution_action != "APPROVE_CREDIT" and self.approved_credit_inr != 0:
            raise ValueError("approved_credit_inr must be 0 unless APPROVE_CREDIT is chosen")
        return self


class FeedbackCreateRequest(BaseModel):
    """Request body for ``POST /v1/ops/feedback`` (operator/reviewer feedback capture)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str = Field(min_length=3, max_length=64)
    actor_id: str = Field(min_length=2, max_length=64)
    rating: int = Field(ge=1, le=5)
    category: Literal[
        "accuracy",
        "policy_grounding",
        "empathy",
        "credit_amount",
        "escalation",
        "safety",
        "other",
    ] = "other"
    comment: str = Field(default="", max_length=500)
    trace_id: str = Field(default="", max_length=64)
    operation_id: str = Field(default="", max_length=128)
