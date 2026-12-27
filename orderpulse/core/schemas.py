"""Core Pydantic v2 domain models shared across protocols, tools, agent, and API."""

import math
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class OrderFeatures(BaseModel):
    """Typed feature input describing an order for risk scoring.

    Attributes:
        order_id: Unique Zomato order identifier (``ZMT-{CITY}-{YYYYMMDD}-{6 digits}``).
        restaurant_id: Unique restaurant identifier or ``unknown``.
        zone_id: Delivery zone identifier (e.g., ``BLR-KORAMANGALA-05``).
        rider_id: Assigned rider identifier or ``unknown``.
        order_placed_at: Timestamp when order was placed (Asia/Kolkata).
        distance_km: Straight-line Haversine distance in kilometers.
        city: City name.
        city_type: Urban classification (Metropolitan, Urban, Semi-Urban).
        weather: Weather condition at order time.
        traffic_density: Ordered traffic density (Low, Medium, High, Jam).
        vehicle_type: Delivery partner vehicle category.
        is_festival: Whether order occurred during a festival peak.
        multiple_deliveries: Count of batched deliveries on the same trip (0-3).
        order_value_inr: Order basket total in INR.
        kitchen_note: Optional kitchen preparation note text.
        dense_features: Optional pre-computed dense feature vector (32 floats).
        kitchen_note_embedding: Optional pre-computed 384-d MiniLM embedding.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")
    restaurant_id: str = "unknown"
    zone_id: str = "unknown"
    rider_id: str = "unknown"
    order_placed_at: datetime
    distance_km: float = Field(ge=0.0, le=100.0)
    city: str = "unknown"
    city_type: Literal["Metropolitan", "Urban", "Semi-Urban", "unknown"] = "Metropolitan"
    weather: str = "Sunny"
    traffic_density: Literal["Low", "Medium", "High", "Jam", "unknown"] = "Medium"
    vehicle_type: str = "motorcycle"
    is_festival: bool = False
    multiple_deliveries: int = Field(default=0, ge=0, le=3)
    order_value_inr: float = Field(default=380.0, ge=0.0)
    kitchen_note: str = ""
    dense_features: list[float] | None = None
    kitchen_note_embedding: list[float] | None = None


class RiskPrediction(BaseModel):
    """Calibrated delay and SLA breach prediction output from ``OrderPulseNet``.

    Attributes:
        order_id: Order identifier scored.
        predicted_delay_min: Expected delivery delay relative to promised ETA (minutes).
        sla_breach_probability: Calibrated probability that ``delay_min > 10``.
        risk_band: Categorical risk tier (LOW, MEDIUM, HIGH).
        top_drivers: Top contributing features or signals behind the score.
        model_version: Registry version identifier used for inference.
        latency_ms: Inference latency in milliseconds.
        delay_interval_low: Lower bound of split conformal delay prediction interval (min).
        delay_interval_high: Upper bound of split conformal delay prediction interval (min).
        delay_interval_coverage: Nominal coverage level of conformal interval (e.g., ``0.90``).
    """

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


class PolicyChunk(BaseModel):
    """Retrieved Zomato policy clause chunk with hybrid retrieval score.

    Attributes:
        clause_id: Policy clause identifier (e.g., ``CX-REF-2.3``).
        section: Policy category (refund, delay, cold_food, gold, fraud, escalation).
        text: Full clause text.
        max_credit_inr: Machine-readable credit cap in INR if specified.
        score: Hybrid cosine + normalized BM25 relevance score.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    clause_id: str
    section: str
    text: str
    max_credit_inr: float | None = None
    score: float = Field(ge=0.0)


class Message(BaseModel):
    """Chat message passed to an ``LLMClient``.

    Attributes:
        role: Message role (system, user, assistant, tool).
        content: Text content of the message.
        name: Optional tool or participant name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class ToolSpec(BaseModel):
    """JSON schema specification of an agent tool exposed to an LLM.

    Attributes:
        name: Exact tool function name.
        description: Concise description of tool behaviour and when to invoke it.
        parameters_schema: JSON Schema dictionary for tool arguments.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    parameters_schema: dict[str, object]


class ToolCall(BaseModel):
    """Structured tool invocation emitted by an LLM response.

    Attributes:
        name: Invoked tool name.
        arguments: Parsed JSON arguments dictionary.
        call_id: Optional provider call identifier.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    arguments: dict[str, object]
    call_id: str = ""


class LLMResponse(BaseModel):
    """Unified response returned by an ``LLMClient``.

    Attributes:
        content: Raw text or JSON string response.
        tool_calls: Optional list of tool calls requested by the model.
        model: Underlying model identifier.
        provider: Provider identifier (e.g., ``ollama``, ``openai``, ``anthropic``, ``gemini``, ``deterministic_offline``).
        latency_ms: Provider round-trip latency in milliseconds.
        prompt_tokens: Input/prompt token count reported by the provider (0 if offline/unreported).
        completion_tokens: Output/completion token count reported by the provider.
        total_tokens: Total token count reported by the provider.
        estimated_cost_usd: Estimated API cost in USD (``0.0`` for local/offline).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    model: str = ""
    provider: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class ResolutionDecision(BaseModel):
    """Structured action proposed by the resolution agent with hard Pydantic bounds.

    Attributes:
        action: Chosen resolution action.
        credit_inr: Proposed credit amount in INR (0-500).
        policy_clauses: Cited policy clause identifiers supporting the decision.
        customer_message: Empathetic English or Hinglish message for the customer.
        language: Language of ``customer_message``.
        reasoning_summary: Brief internal reasoning trace for auditability.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def clause_format(cls, v: list[str]) -> list[str]:
        """Validate that every cited clause follows Zomato SOP clause ID formatting.

        Args:
            v: List of policy clause identifiers.

        Returns:
            Validated list of clause identifiers.

        Raises:
            ValueError: If any identifier does not match the SOP clause pattern.
        """
        if not all(re.fullmatch(r"[A-Z]+-[A-Z]*-?\d+(\.\d+)?", c) for c in v):
            raise ValueError("invalid clause id")
        return v


class ActionResult(BaseModel):
    """Outcome of executing a bounded resolution action against the ledger/escalation system.

    Attributes:
        status: Execution result status.
        final_credit_inr: Clamped credit amount written to the credit ledger.
        ledger_id: Unique credit ledger entry identifier, if credit was issued.
        escalation_ticket_id: Human-handoff ticket identifier, if escalated.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["EXECUTED", "ESCALATED", "SKIPPED"]
    final_credit_inr: int = Field(default=0, ge=0, le=500)
    ledger_id: str | None = None
    escalation_ticket_id: str | None = None


def to_float(value: object, default: float = 0.0) -> float:
    """Safely coerce a dynamically typed scalar to finite ``float``."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    if isinstance(value, str):
        try:
            parsed = float(value)
            return parsed if math.isfinite(parsed) else default
        except ValueError:
            return default
    try:
        parsed = float(str(value))
        return parsed if math.isfinite(parsed) else default
    except ValueError:
        return default


def to_int(value: object, default: int = 0) -> int:
    """Safely coerce a dynamically typed scalar to ``int``."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    if isinstance(value, str):
        try:
            parsed = float(value)
            return int(parsed) if math.isfinite(parsed) else default
        except ValueError:
            return default
    try:
        parsed = float(str(value))
        return int(parsed) if math.isfinite(parsed) else default
    except ValueError:
        return default
