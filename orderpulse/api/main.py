"""Async FastAPI application serving risk scoring, agent resolution, streaming, and metrics."""

import json
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from orderpulse.api.deps import AppContainer, create_app_container, get_container
from orderpulse.api.schemas import (
    AgentResolveRequest,
    AgentResolveResponse,
    HealthResponse,
    RiskScoreRequest,
    RiskScoreResponse,
)
from orderpulse.core.logging import get_logger, set_trace_id
from orderpulse.core.schemas import OrderFeatures, to_int

_logger = get_logger("orderpulse.api.main")

_REQ_COUNTER = Counter(
    "orderpulse_http_requests_total",
    "Total HTTP requests handled by OrderPulse API",
    ["endpoint", "status"],
)
_REQ_LATENCY = Histogram(
    "orderpulse_request_latency_seconds",
    "Request latency distribution per endpoint",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.02, 0.04, 0.1, 0.25, 0.5, 1.0, 2.5, 3.5, 5.0),
)


class SlidingWindowRateLimiter:
    """Thread-safe and async-safe in-memory per-client rate limiter."""

    def __init__(self, max_requests_per_min: int = 60) -> None:
        """Initialize per-IP 60-second sliding window tracker."""
        self.max_requests = max_requests_per_min
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        """Raise HTTP 429 if client exceeds configured requests per minute."""
        now = time.monotonic()
        with self._lock:
            dq = self._hits[client_key]
            while dq and now - dq[0] > 60.0:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            dq.append(now)


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Construct the FastAPI app with lifespan loading, rate limiting, and routes.

    Args:
        container: Optional pre-built ``AppContainer`` (used in tests).

    Returns:
        Configured ``FastAPI`` application instance.
    """

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.container = container or create_app_container()
        app_instance.state.rate_limiter = SlidingWindowRateLimiter(
            max_requests_per_min=app_instance.state.container.settings.api_rate_limit_per_min
        )
        yield

    application = FastAPI(
        title="OrderPulse API",
        version="1.0.0",
        description="Delivery Risk Intelligence & Autonomous Order-Resolution Agent",
        lifespan=lifespan,
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        _logger.error(
            "unhandled_api_error", path=request.url.path, error=str(exc), trace_id=trace_id
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "trace_id": trace_id},
        )

    async def _enforce_rate_limit(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        client_host = request.client.host if request.client else "local"
        limiter.check(client_host)

    @application.get("/v1/health", response_model=HealthResponse)
    async def health(ctx: Annotated[AppContainer, Depends(get_container)]) -> HealthResponse:
        """Return service readiness, active model version, clause count, and uptime."""
        uptime = round(time.monotonic() - ctx.started_at, 2)
        return HealthResponse(
            status="ok",
            model_version=f"orderpulse-net-{ctx.predictor.bundle.version}",
            policy_clauses=len(ctx.retriever.known_clause_ids),
            uptime_s=uptime,
        )

    @application.get("/metrics")
    async def metrics() -> Response:
        """Expose Prometheus request counters and latency histograms."""
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post(
        "/v1/risk/score",
        response_model=RiskScoreResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def score_risk(
        payload: RiskScoreRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> RiskScoreResponse:
        """Predict delivery delay and calibrated SLA breach probability for a live order."""
        t0 = time.perf_counter()
        order = OrderFeatures(
            order_id=payload.order_id,
            restaurant_id=payload.restaurant_id,
            zone_id=payload.zone_id,
            rider_id=payload.rider_id,
            order_placed_at=payload.order_placed_at,
            distance_km=payload.distance_km,
            city=payload.city,
            city_type=payload.city_type,
            weather=payload.weather,
            traffic_density=payload.traffic_density,
            vehicle_type=payload.vehicle_type,
            is_festival=payload.is_festival,
            multiple_deliveries=payload.multiple_deliveries,
            order_value_inr=payload.order_value_inr,
            kitchen_note=payload.kitchen_note,
        )
        pred = await ctx.predictor.predict(order)
        elapsed_s = time.perf_counter() - t0
        _REQ_LATENCY.labels(endpoint="/v1/risk/score").observe(elapsed_s)
        _REQ_COUNTER.labels(endpoint="/v1/risk/score", status="200").inc()

        return RiskScoreResponse(
            order_id=pred.order_id,
            predicted_delay_min=pred.predicted_delay_min,
            sla_breach_probability=pred.sla_breach_probability,
            risk_band=pred.risk_band,
            top_drivers=pred.top_drivers,
            model_version=pred.model_version,
            latency_ms=round(elapsed_s * 1000.0, 2),
            delay_interval_low=pred.delay_interval_low,
            delay_interval_high=pred.delay_interval_high,
            delay_interval_coverage=pred.delay_interval_coverage,
        )

    @application.post(
        "/v1/agent/resolve",
        response_model=AgentResolveResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def resolve_order(
        payload: AgentResolveRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> AgentResolveResponse:
        """Investigate and resolve a disputed or high-risk order within policy guardrails."""
        t0 = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(trace_id)

        state = await ctx.agent.resolve(
            order_id=payload.order_id,
            customer_id=payload.customer_id,
            channel=payload.channel,
            message=payload.message,
            trace_id=trace_id,
        )
        decision = state["decision"]
        action_res = state["action_result"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _REQ_LATENCY.labels(endpoint="/v1/agent/resolve").observe(elapsed_ms / 1000.0)
        _REQ_COUNTER.labels(endpoint="/v1/agent/resolve", status="200").inc()

        action_str = str(decision["action"])
        return AgentResolveResponse(
            decision=cast(
                "Literal['NOTIFY', 'ISSUE_CREDIT', 'REROUTE_ALERT', 'ESCALATE']", action_str
            ),
            credit_inr=to_int(action_res["final_credit_inr"]),
            policy_clauses=[str(c) for c in decision["policy_clauses"]],  # type: ignore[attr-defined]
            customer_message=str(decision["customer_message"]),
            escalated=(action_str == "ESCALATE"),
            guardrail_flags=[str(f) for f in state.get("guardrail_flags", [])],
            trace_id=trace_id,
            latency_ms=elapsed_ms,
        )

    @application.post(
        "/v1/agent/resolve/stream",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def resolve_order_stream(
        payload: AgentResolveRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> StreamingResponse:
        """Stream resolution tokens and final structured metadata via Server-Sent Events."""
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(trace_id)

        async def _event_stream() -> AsyncIterator[str]:
            t0 = time.perf_counter()
            try:
                state = await ctx.agent.resolve(
                    order_id=payload.order_id,
                    customer_id=payload.customer_id,
                    channel=payload.channel,
                    message=payload.message,
                    trace_id=trace_id,
                )
                decision = state["decision"]
                action_res = state["action_result"]
                msg = str(decision["customer_message"])
                for word in msg.split(" "):
                    yield f"data: {json.dumps({'type': 'token', 'text': word + ' '})}\n\n"
                final_payload = {
                    "type": "final",
                    "decision": decision["action"],
                    "credit_inr": action_res["final_credit_inr"],
                    "policy_clauses": decision["policy_clauses"],
                    "escalated": decision["action"] == "ESCALATE",
                    "guardrail_flags": state.get("guardrail_flags", []),
                    "trace_id": trace_id,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                yield f"data: {json.dumps(final_payload)}\n\n"
            except Exception as exc:
                _logger.error("agent_stream_error", trace_id=trace_id, error=str(exc))
                err_payload = {
                    "type": "error",
                    "detail": "Stream resolution failed",
                    "trace_id": trace_id,
                }
                yield f"data: {json.dumps(err_payload)}\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    return application


app = create_app()
