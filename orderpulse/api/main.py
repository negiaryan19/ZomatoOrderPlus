"""Async FastAPI application serving risk scoring, agent resolution, streaming, and metrics."""

import asyncio
import hmac
import json
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from orderpulse.api.deps import AppContainer, create_app_container, get_container
from orderpulse.api.schemas import (
    AgentResolveRequest,
    AgentResolveResponse,
    BatchRiskScoreRequest,
    BatchRiskScoreResponse,
    ErrorResponse,
    EscalationListResponse,
    EscalationResolveRequest,
    EscalationTicketResponse,
    FeedbackCreateRequest,
    HealthResponse,
    PolicySearchRequest,
    PolicySearchResponse,
    RiskScoreRequest,
    RiskScoreResponse,
)
from orderpulse.core.logging import get_logger, get_trace_id, set_trace_id
from orderpulse.core.schemas import OrderFeatures, RiskPrediction, to_int
from orderpulse.persistence.errors import (
    IdempotencyConflictError,
    OperationInProgressError,
)
from orderpulse.persistence.postgres import PostgresLedgerRepository

_logger = get_logger("orderpulse.api.main")
_DEV_OPERATOR_TOKEN = "orderpulse-local-dev-token"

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
_SHADOW_DELAY_DIFF = Histogram(
    "orderpulse_shadow_delay_diff_minutes",
    "Absolute delay prediction delta between champion and shadow challenger models",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
)
_SHADOW_ERRORS = Counter(
    "orderpulse_shadow_errors_total",
    "Errors encountered during non-blocking shadow challenger scoring",
)
_DB_POOL_IN_USE = Gauge(
    "orderpulse_db_pool_in_use",
    "Number of checked-out PostgreSQL connections",
)
_DB_POOL_MAX = Gauge(
    "orderpulse_db_pool_max",
    "Maximum configured PostgreSQL pool size",
)
_DB_TX_ERRORS = Counter(
    "orderpulse_db_tx_errors_total",
    "Database transaction or idempotency failures",
    ["operation"],
)
_AGENT_FALLBACKS = Counter(
    "orderpulse_agent_fallback_total",
    "Agent resolutions that triggered deterministic fallback",
    ["reason"],
)
_CREDITS_COMMITTED = Counter(
    "orderpulse_credits_committed_total",
    "Wallet credits committed to the durable ledger",
    ["action_type"],
)
_DUP_CREDITS_BLOCKED = Counter(
    "orderpulse_duplicate_credits_blocked_total",
    "Duplicate autonomous credit attempts blocked by database/guardrail checks",
    ["reason"],
)
_OUTBOX_BACKLOG = Gauge(
    "orderpulse_outbox_backlog_count",
    "Pending transactional outbox events waiting for publication",
)
_OUTBOX_OLDEST_AGE = Gauge(
    "orderpulse_outbox_oldest_age_seconds",
    "Age in seconds of the oldest pending transactional outbox event",
)
_JOB_COUNT_GAUGE = Gauge(
    "orderpulse_background_jobs_count",
    "Current durable background job counts by state",
    ["status"],
)
_JOB_RETRIES_GAUGE = Gauge(
    "orderpulse_job_retries_total",
    "Cumulative retry count across durable background jobs",
)
_NOTIF_COUNT_GAUGE = Gauge(
    "orderpulse_notifications_count",
    "Notification delivery ledger counts by status",
    ["status"],
)
_INVARIANT_VIOLATIONS = Gauge(
    "orderpulse_invariant_violations_total",
    "Financial invariant violation count by invariant name",
    ["invariant"],
)
_FEEDBACK_SUBMISSIONS = Counter(
    "orderpulse_feedback_submissions_total",
    "Operator/reviewer feedback items captured for later quality review",
    ["category"],
)


class SlidingWindowRateLimiter:
    """Thread-safe and async-safe bounded per-client rate limiter."""

    def __init__(self, max_requests_per_min: int = 60, max_clients: int = 10_000) -> None:
        """Initialize per-IP 60-second sliding window tracker."""
        self.max_requests = max_requests_per_min
        self.max_clients = max_clients
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        """Raise HTTP 429 if client exceeds configured requests per minute."""
        now = time.monotonic()
        with self._lock:
            dq = self._hits.get(client_key)
            if dq is None:
                if len(self._hits) >= self.max_clients:
                    stale = [k for k, q in self._hits.items() if not q or (now - q[-1] > 60.0)]
                    for k in stale:
                        del self._hits[k]
                    if len(self._hits) >= self.max_clients:
                        oldest_key = next(iter(self._hits))
                        del self._hits[oldest_key]
                dq = deque()
                self._hits[client_key] = dq
            while dq and now - dq[0] > 60.0:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            dq.append(now)


def _to_order_features(
    payload: RiskScoreRequest,
    ctx: AppContainer | None = None,
) -> OrderFeatures:
    """Map a request to canonical stored features when the order is known."""
    if ctx is not None and payload.order_id in ctx.store.features_by_id:
        return ctx.store.get_order_features(payload.order_id)
    return OrderFeatures(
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


def _to_risk_response(pred: RiskPrediction, latency_ms: float) -> RiskScoreResponse:
    """Map ``RiskPrediction`` to frozen ``RiskScoreResponse``."""
    return RiskScoreResponse(
        order_id=pred.order_id,
        predicted_delay_min=pred.predicted_delay_min,
        sla_breach_probability=pred.sla_breach_probability,
        risk_band=pred.risk_band,
        top_drivers=pred.top_drivers,
        model_version=pred.model_version,
        latency_ms=latency_ms,
        delay_interval_low=pred.delay_interval_low,
        delay_interval_high=pred.delay_interval_high,
        delay_interval_coverage=pred.delay_interval_coverage,
    )


def _authorize_agent_caller(
    request: Request,
    payload: AgentResolveRequest,
    ctx: AppContainer,
) -> None:
    """Authenticate caller credentials and verify customer ownership before resolving order."""
    auth_header = request.headers.get("Authorization", "")
    api_key_header = request.headers.get("X-API-Key", "")
    supplied_token = ""
    if auth_header.lower().startswith("bearer "):
        supplied_token = auth_header[7:].strip()
    elif api_key_header:
        supplied_token = api_key_header.strip()

    bound_customer: str | None = None
    for tok, cid in ctx.settings.api_customer_tokens.items():
        if supplied_token and hmac.compare_digest(supplied_token, tok):
            bound_customer = cid
            break

    expected_token = ctx.settings.api_auth_token.strip()
    is_prod = ctx.settings.app_env.strip().lower() == "production"
    operator_token_allowed = bool(expected_token) and not (
        is_prod and expected_token == _DEV_OPERATOR_TOKEN
    )
    operator_auth = bool(
        operator_token_allowed
        and supplied_token
        and hmac.compare_digest(supplied_token, expected_token)
    )

    if bound_customer is None and not operator_auth:
        raise HTTPException(status_code=401, detail="Missing or invalid authentication credentials")

    caller_customer = request.headers.get("X-Customer-Id", "").strip()
    if bound_customer is not None:
        if not hmac.compare_digest(bound_customer, payload.customer_id) or (
            caller_customer and not hmac.compare_digest(caller_customer, bound_customer)
        ):
            raise HTTPException(
                status_code=403, detail="Authenticated principal does not match customer_id"
            )
    else:
        sig_header = request.headers.get("X-Customer-Signature", "").strip().lower()
        expected_sig = hmac.new(
            expected_token.encode("utf-8"),
            payload.customer_id.encode("utf-8"),
            "sha256",
        ).hexdigest()
        has_valid_sig = bool(sig_header and hmac.compare_digest(sig_header, expected_sig))
        is_prod = ctx.settings.app_env.strip().lower() == "production"
        if is_prod and not has_valid_sig:
            raise HTTPException(
                status_code=403,
                detail="Production operator calls require a valid X-Customer-Signature or customer-scoped token",
            )
        if not caller_customer or not hmac.compare_digest(caller_customer, payload.customer_id):
            raise HTTPException(
                status_code=403, detail="Authenticated principal does not match customer_id"
            )

    ok, reason = ctx.store.verify_order_ownership(payload.order_id, payload.customer_id)
    if not ok:
        if reason == "unknown_order":
            raise HTTPException(status_code=404, detail="Order not found")
        raise HTTPException(status_code=403, detail="Caller is not authorized for this order")


def _authorize_operator(request: Request, ctx: AppContainer) -> None:
    """Require strict operator token for HITL escalation queue access and resolution."""
    auth_header = request.headers.get("Authorization", "")
    api_key_header = request.headers.get("X-API-Key", "")
    supplied_token = ""
    if auth_header.lower().startswith("bearer "):
        supplied_token = auth_header[7:].strip()
    elif api_key_header:
        supplied_token = api_key_header.strip()

    expected_token = ctx.settings.api_auth_token.strip()
    is_prod = ctx.settings.app_env.strip().lower() == "production"
    if not supplied_token:
        raise HTTPException(status_code=401, detail="Missing operator authentication token")
    if is_prod and expected_token == _DEV_OPERATOR_TOKEN:
        raise HTTPException(
            status_code=403,
            detail="Default development operator token is disabled in production",
        )
    if not expected_token or not hmac.compare_digest(supplied_token, expected_token):
        raise HTTPException(
            status_code=403,
            detail="Operator authentication token required for escalation queue",
        )


def _to_escalation_response(ticket: dict[str, object]) -> EscalationTicketResponse:
    clauses_raw = ticket.get("clauses", [])
    clauses = [str(c) for c in clauses_raw] if isinstance(clauses_raw, list) else []
    status_raw = str(ticket.get("status", "PENDING")).upper()
    status_val: Literal["PENDING", "RESOLVED"] = (
        "RESOLVED" if status_raw == "RESOLVED" else "PENDING"
    )
    created = str(ticket.get("created_at") or ticket.get("ts") or "")
    return EscalationTicketResponse(
        escalation_ticket_id=str(ticket.get("escalation_ticket_id", "")),
        order_id=str(ticket.get("order_id", "")),
        action=str(ticket.get("action", "ESCALATE")),
        clauses=clauses,
        reasoning=str(ticket.get("reasoning", "")),
        status=status_val,
        created_at=created,
        resolved_at=(str(ticket["resolved_at"]) if ticket.get("resolved_at") is not None else None),
        resolution_action=(
            str(ticket["resolution_action"])
            if ticket.get("resolution_action") is not None
            else None
        ),
        approved_credit_inr=to_int(ticket.get("approved_credit_inr"), 0),
        operator_id=(str(ticket["operator_id"]) if ticket.get("operator_id") is not None else None),
        operator_note=(
            str(ticket["operator_note"]) if ticket.get("operator_note") is not None else None
        ),
    )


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
        try:
            yield
        finally:
            aclose = getattr(app_instance.state.container.llm_client, "aclose", None)
            if callable(aclose):
                res = aclose()
                if asyncio.iscoroutine(res):
                    await res
            store_close = getattr(app_instance.state.container.store.storage, "close", None)
            if callable(store_close):
                store_close()
            broker_obj = getattr(app_instance.state.container, "broker", None)
            broker_close = getattr(broker_obj, "close", None)
            if callable(broker_close):
                broker_close()

    application = FastAPI(
        title="OrderPulse API",
        version="1.1.0",
        description="Delivery Risk Intelligence & Autonomous Order-Resolution Agent",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def _trace_and_metrics_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_trace = request.headers.get("X-Trace-ID", "").strip() or f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(req_trace)
        path = request.url.path
        t0 = time.perf_counter()
        status_code = "500"
        try:
            response = await call_next(request)
            status_code = str(response.status_code)
            response.headers["X-Trace-ID"] = req_trace
            return response
        finally:
            if path.startswith("/v1/"):
                route = request.scope.get("route")
                route_path = getattr(route, "path", None)
                endpoint_label = route_path if isinstance(route_path, str) else "unmatched"
                _REQ_LATENCY.labels(endpoint=endpoint_label).observe(time.perf_counter() - t0)
                _REQ_COUNTER.labels(endpoint=endpoint_label, status=status_code).inc()

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        trace_id = get_trace_id() or f"tr_{uuid.uuid4().hex[:12]}"
        _logger.exception(
            "unhandled_api_error", path=request.url.path, error=str(exc), trace_id=trace_id
        )
        err_body = ErrorResponse(detail="Internal server error", trace_id=trace_id)
        return JSONResponse(
            status_code=500,
            content=err_body.model_dump(),
            headers={"X-Trace-ID": trace_id},
        )

    async def _enforce_rate_limit(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        client_host = request.client.host if request.client else "local"
        limiter.check(client_host)

    async def _require_operator(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> None:
        _authorize_operator(request, ctx)

    @application.get("/v1/health", response_model=HealthResponse)
    async def health(ctx: Annotated[AppContainer, Depends(get_container)]) -> HealthResponse:
        """Return service readiness, active model version, clause count, and uptime."""
        uptime = round(time.monotonic() - ctx.started_at, 2)
        return HealthResponse(
            status="ok",
            model_version=f"orderpulse-net-{ctx.predictor.bundle.version}",
            policy_clauses=len(ctx.retriever.known_clause_ids),
            uptime_s=uptime,
            llm_backend=type(ctx.llm_client).__name__,
        )

    @application.get("/v1/health/live")
    async def health_live(
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> dict[str, object]:
        """Liveness probe confirming the API process event loop is responsive."""
        return {"status": "alive", "uptime_s": round(time.monotonic() - ctx.started_at, 2)}

    @application.get("/v1/health/ready")
    async def health_ready(ctx: Annotated[AppContainer, Depends(get_container)]) -> JSONResponse:
        """Readiness probe distinguishing required DB outage (503) from optional broker/notif degradation (200)."""
        checks: dict[str, dict[str, object]] = {}
        required_ok = True
        degraded = False

        storage = ctx.store.storage
        if isinstance(storage, PostgresLedgerRepository):
            db_ok, db_detail = await asyncio.to_thread(storage.ping, 2.0)
            checks["database"] = {"backend": "postgres", "ok": db_ok, "detail": db_detail}
            if not db_ok:
                required_ok = False
        elif storage is not None:
            checks["database"] = {"backend": "sqlite", "ok": True, "detail": "ok"}
        else:
            checks["database"] = {"backend": "jsonl", "ok": True, "detail": "local_jsonl"}

        if ctx.broker is not None:
            br_ok, br_detail = await asyncio.to_thread(ctx.broker.ping, 1.5)
            checks["broker"] = {"backend": "redis_streams", "ok": br_ok, "detail": br_detail}
            if not br_ok:
                degraded = True
        else:
            checks["broker"] = {"backend": "unconfigured", "ok": True, "detail": "optional"}

        if ctx.notification_adapter is not None:
            n_ok, n_detail = ctx.notification_adapter.health_check()
            checks["notifications"] = {
                "adapter": ctx.notification_adapter.name,
                "ok": n_ok,
                "detail": n_detail,
            }
            if not n_ok:
                degraded = True

        status_label = "not_ready" if not required_ok else ("degraded" if degraded else "ready")
        code = 200 if required_ok else 503
        return JSONResponse(
            status_code=code,
            content={
                "status": status_label,
                "ledger_backend": ctx.settings.ledger_backend,
                "checks": checks,
            },
        )

    @application.get("/metrics")
    async def metrics(request: Request) -> Response:
        """Expose low-cardinality Prometheus counters, gauges, and latency histograms."""
        ctx: AppContainer | None = getattr(request.app.state, "container", None)
        if ctx is not None and isinstance(ctx.store.storage, PostgresLedgerRepository):
            try:
                snap = await asyncio.to_thread(ctx.store.storage.get_ops_snapshot)
                pool = cast(dict[str, int], snap.get("pool", {}))
                _DB_POOL_IN_USE.set(pool.get("pool_in_use", 0))
                _DB_POOL_MAX.set(pool.get("pool_max", 0))
                outbox = cast(dict[str, object], snap.get("outbox", {}))
                _OUTBOX_BACKLOG.set(to_int(outbox.get("pending"), 0))
                _OUTBOX_OLDEST_AGE.set(float(outbox.get("oldest_pending_age_s") or 0.0))  # type: ignore[arg-type]
                jobs = cast(dict[str, object], snap.get("jobs", {}))
                j_counts = cast(dict[str, int], jobs.get("counts", {}))
                for st_name in ("queued", "running", "retrying", "succeeded", "failed"):
                    _JOB_COUNT_GAUGE.labels(status=st_name).set(j_counts.get(st_name, 0))
                _JOB_RETRIES_GAUGE.set(to_int(jobs.get("total_retries"), 0))
                n_counts = cast(dict[str, int], snap.get("notifications", {}))
                for st_name in ("queued", "delivered", "failed"):
                    _NOTIF_COUNT_GAUGE.labels(status=st_name).set(n_counts.get(st_name, 0))
                invs = cast(dict[str, int], snap.get("financial_invariants", {}))
                for inv_name, inv_val in invs.items():
                    _INVARIANT_VIOLATIONS.labels(invariant=inv_name).set(inv_val)
            except Exception as exc:
                _DB_TX_ERRORS.labels(operation="metrics_scrape").inc()
                _logger.warning("metrics_ops_refresh_failed", error=type(exc).__name__)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    shadow_tasks: set[asyncio.Task[None]] = set()

    async def _run_shadow_score(
        shadow_pred_obj: AppContainer,
        features: OrderFeatures,
        champion_delay_min: float,
    ) -> None:
        challenger = shadow_pred_obj.shadow_predictor
        if challenger is None:
            return
        try:
            shadow_pred = await challenger.predict(features)
            delta = abs(shadow_pred.predicted_delay_min - champion_delay_min)
            _SHADOW_DELAY_DIFF.observe(delta)
            _logger.debug(
                "shadow_score_compared",
                order_id=features.order_id,
                champion_delay_min=champion_delay_min,
                shadow_delay_min=shadow_pred.predicted_delay_min,
                abs_diff_min=round(delta, 4),
            )
        except Exception as exc:
            _SHADOW_ERRORS.inc()
            _logger.warning("shadow_score_failed", order_id=features.order_id, error=str(exc))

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
        order_features = _to_order_features(payload, ctx)
        pred = await ctx.predictor.predict(order_features)
        if ctx.shadow_predictor is not None:
            task = asyncio.create_task(
                _run_shadow_score(ctx, order_features, pred.predicted_delay_min)
            )
            shadow_tasks.add(task)
            task.add_done_callback(shadow_tasks.discard)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _to_risk_response(pred, elapsed_ms)

    @application.post(
        "/v1/risk/score/batch",
        response_model=BatchRiskScoreResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def score_risk_batch(
        payload: BatchRiskScoreRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> BatchRiskScoreResponse:
        """Predict calibrated SLA breach risk and conformal intervals across a batch."""
        t0 = time.perf_counter()
        preds = await asyncio.gather(
            *(ctx.predictor.predict(_to_order_features(item, ctx)) for item in payload.orders)
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BatchRiskScoreResponse(
            results=[_to_risk_response(p, p.latency_ms) for p in preds],
            latency_ms=elapsed_ms,
        )

    @application.post(
        "/v1/policy/search",
        response_model=PolicySearchResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def search_policy(
        payload: PolicySearchRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> PolicySearchResponse:
        """Search Zomato SOP clauses with Hinglish expansion and stage-2 domain reranking."""
        t0 = time.perf_counter()
        filters: dict[str, str] = {}
        if payload.section is not None:
            filters["section"] = payload.section
        if payload.is_gold:
            filters["is_gold"] = "true"
        clauses = await ctx.retriever.search(payload.query, k=payload.k, filters=filters or None)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PolicySearchResponse(clauses=clauses, latency_ms=elapsed_ms)

    @application.post(
        "/v1/agent/resolve",
        response_model=AgentResolveResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def resolve_order(
        request: Request,
        payload: AgentResolveRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> AgentResolveResponse:
        """Investigate and resolve a disputed or high-risk order within policy guardrails."""
        _authorize_agent_caller(request, payload, ctx)
        t0 = time.perf_counter()
        trace_id = get_trace_id() or f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(trace_id)

        try:
            state = await ctx.agent.resolve(
                order_id=payload.order_id,
                customer_id=payload.customer_id,
                channel=payload.channel,
                message=payload.message,
                trace_id=trace_id,
                idempotency_key=payload.idempotency_key,
            )
        except IdempotencyConflictError as exc:
            _DB_TX_ERRORS.labels(operation="idempotency_conflict").inc()
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OperationInProgressError as exc:
            _DB_TX_ERRORS.labels(operation="operation_in_progress").inc()
            raise HTTPException(
                status_code=409,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_s)},
            ) from exc

        decision = state["decision"]
        action_res = state["action_result"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        flags = [str(f) for f in state.get("guardrail_flags", [])]
        action_str = str(decision["action"])
        credit_committed = to_int(action_res["final_credit_inr"])
        if bool(state.get("fallback_used", False)):
            _AGENT_FALLBACKS.labels(reason="llm_or_tool_fallback").inc()
        if "duplicate_order_credit_blocked" in flags:
            _DUP_CREDITS_BLOCKED.labels(reason="order_already_credited").inc()
        if credit_committed > 0 and "idempotent_operation_replayed" not in flags:
            _CREDITS_COMMITTED.labels(action_type="ISSUE_CREDIT").inc()

        return AgentResolveResponse(
            decision=cast(
                "Literal['NOTIFY', 'ISSUE_CREDIT', 'REROUTE_ALERT', 'ESCALATE']", action_str
            ),
            credit_inr=credit_committed,
            policy_clauses=[str(c) for c in decision["policy_clauses"]],  # type: ignore[attr-defined]
            customer_message=str(decision["customer_message"]),
            escalated=(action_str == "ESCALATE"),
            guardrail_flags=flags,
            trace_id=trace_id,
            latency_ms=elapsed_ms,
        )

    @application.post(
        "/v1/agent/resolve/stream",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def resolve_order_stream(
        request: Request,
        payload: AgentResolveRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> StreamingResponse:
        """Stream resolution tokens and final structured metadata via Server-Sent Events."""
        _authorize_agent_caller(request, payload, ctx)
        trace_id = get_trace_id() or f"tr_{uuid.uuid4().hex[:12]}"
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
                    idempotency_key=payload.idempotency_key,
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

    @application.get(
        "/v1/escalations",
        response_model=EscalationListResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def list_escalations(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        status: Literal["PENDING", "RESOLVED"] | None = None,
        limit: int = 50,
    ) -> EscalationListResponse:
        """List human-in-the-loop escalation tickets (operator token required)."""
        _authorize_operator(request, ctx)
        safe_limit = max(1, min(limit, 200))
        raw_tickets = await asyncio.to_thread(
            ctx.store.list_escalations, status=status, limit=safe_limit
        )
        tickets = [_to_escalation_response(t) for t in raw_tickets]
        return EscalationListResponse(tickets=tickets, total=len(tickets))

    @application.post(
        "/v1/escalations/{ticket_id}/resolve",
        response_model=EscalationTicketResponse,
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def resolve_escalation(
        ticket_id: str,
        request: Request,
        payload: EscalationResolveRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> EscalationTicketResponse:
        """Atomically approve or reject a pending escalation ticket (operator token required)."""
        _authorize_operator(request, ctx)
        try:
            updated = await asyncio.to_thread(
                ctx.store.resolve_escalation,
                ticket_id=ticket_id,
                resolution_action=payload.resolution_action,
                approved_credit_inr=payload.approved_credit_inr,
                operator_id=payload.operator_id,
                note=payload.note,
            )
            if payload.resolution_action == "APPROVE_CREDIT" and payload.approved_credit_inr > 0:
                _CREDITS_COMMITTED.labels(action_type="OPERATOR_CREDIT").inc()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Escalation ticket not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _to_escalation_response(updated)

    @application.get(
        "/v1/ops/status",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_status(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> dict[str, object]:
        """Return measured backend, outbox, job, notification, and invariant telemetry (operator auth required)."""
        _authorize_operator(request, ctx)
        broker_check = {"backend": "unconfigured", "ok": True, "detail": "optional"}
        if ctx.broker is not None:
            br_ok, br_detail = await asyncio.to_thread(ctx.broker.ping, 1.5)
            broker_check = {"backend": "redis_streams", "ok": br_ok, "detail": br_detail}
        notif_check = (
            {
                "adapter": ctx.notification_adapter.name,
                "ok": ctx.notification_adapter.health_check()[0],
                "detail": ctx.notification_adapter.health_check()[1],
            }
            if ctx.notification_adapter is not None
            else {"adapter": "none", "ok": False, "detail": "not_configured"}
        )

        if isinstance(ctx.store.storage, PostgresLedgerRepository):
            snap = await asyncio.to_thread(ctx.store.storage.get_ops_snapshot)
            db_ok, db_detail = await asyncio.to_thread(ctx.store.storage.ping, 1.5)
            return {
                **snap,
                "database_ready": db_ok,
                "database_detail": db_detail,
                "broker": broker_check,
                "notification_adapter": notif_check,
            }
        return {
            "backend": ctx.settings.ledger_backend,
            "database_ready": True,
            "database_detail": "ok",
            "broker": broker_check,
            "notification_adapter": notif_check,
            "pool": {},
            "outbox": {"counts": {}, "pending": 0, "oldest_pending_age_s": 0.0},
            "jobs": {"counts": {}, "pending": 0, "running": 0, "failed": 0, "total_retries": 0},
            "notifications": {},
            "duplicate_credits_blocked": 0,
            "financial_invariants": {},
            "recent_errors": [],
            "note": "Distributed outbox/jobs/DLQ tables are active when LEDGER_BACKEND=postgres.",
        }

    @application.get(
        "/v1/ops/jobs",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_list_jobs(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        status: Literal["queued", "running", "retrying", "succeeded", "failed"] | None = None,
        limit: int = 50,
    ) -> dict[str, object]:
        """List durable background jobs (operator auth required)."""
        _authorize_operator(request, ctx)
        if not isinstance(ctx.store.storage, PostgresLedgerRepository):
            return {"jobs": [], "total": 0, "backend": ctx.settings.ledger_backend}
        rows = await asyncio.to_thread(ctx.store.storage.list_jobs, status=status, limit=limit)
        return {"jobs": rows, "total": len(rows), "backend": "postgres"}

    @application.post(
        "/v1/ops/jobs/{job_id}/retry",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_retry_job(
        job_id: str,
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        operator_id: str = "ops-admin",
    ) -> dict[str, object]:
        """Operator-authorized DLQ retry resetting a ``failed`` job back to ``queued``."""
        _authorize_operator(request, ctx)
        if not isinstance(ctx.store.storage, PostgresLedgerRepository):
            raise HTTPException(
                status_code=400,
                detail="Durable job retries require LEDGER_BACKEND=postgres",
            )
        trace_id = get_trace_id() or ""
        try:
            updated = await asyncio.to_thread(
                ctx.store.storage.retry_failed_job,
                job_id=job_id,
                operator_id=operator_id,
                trace_id=trace_id,
            )
            return updated
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get(
        "/v1/ops/notifications",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_list_notifications(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        status: Literal["queued", "delivered", "failed"] | None = None,
        limit: int = 50,
    ) -> dict[str, object]:
        """List notification delivery attempts and outcomes (operator auth required)."""
        _authorize_operator(request, ctx)
        if not isinstance(ctx.store.storage, PostgresLedgerRepository):
            return {"notifications": [], "total": 0, "backend": ctx.settings.ledger_backend}
        rows = await asyncio.to_thread(
            ctx.store.storage.list_notifications, status=status, limit=limit
        )
        return {"notifications": rows, "total": len(rows), "backend": "postgres"}

    @application.get(
        "/v1/ops/audit",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_list_audit_events(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        order_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, object]:
        """List sanitized approval, credit, and operator adjustment history (operator auth required)."""
        _authorize_operator(request, ctx)
        safe_limit = max(1, min(limit, 200))
        if isinstance(ctx.store.storage, PostgresLedgerRepository):
            rows = await asyncio.to_thread(
                ctx.store.storage.list_audit_events,
                order_id=order_id,
                limit=safe_limit,
            )
            return {"events": rows, "total": len(rows), "backend": "postgres"}
        # SQLite/JSONL fallback: surface committed ledger entries (read-only, sanitized)
        ledger = await asyncio.to_thread(
            lambda: (
                ctx.store.storage.load_ledger()
                if ctx.store.storage is not None
                else list(ctx.store.credit_ledger)
            )
        )
        if order_id:
            ledger = [r for r in ledger if str(r.get("order_id", "")) == order_id]
        recent = list(reversed(ledger))[:safe_limit]
        return {"events": recent, "total": len(recent), "backend": ctx.settings.ledger_backend}

    @application.post(
        "/v1/ops/feedback",
        dependencies=[Depends(_enforce_rate_limit), Depends(_require_operator)],
    )
    async def ops_submit_feedback(
        payload: FeedbackCreateRequest,
        ctx: Annotated[AppContainer, Depends(get_container)],
    ) -> dict[str, object]:
        """Persist sanitized operator/reviewer feedback for later quality review (operator auth required)."""
        storage = ctx.store.storage
        if storage is None or not hasattr(storage, "record_feedback"):
            raise HTTPException(
                status_code=400,
                detail="Persistent feedback capture requires LEDGER_BACKEND=sqlite or postgres",
            )
        trace_id = payload.trace_id or get_trace_id() or ""
        record = await asyncio.to_thread(
            storage.record_feedback,
            order_id=payload.order_id,
            actor_id=payload.actor_id,
            rating=payload.rating,
            category=payload.category,
            comment=payload.comment,
            trace_id=trace_id,
            operation_id=payload.operation_id,
        )
        _FEEDBACK_SUBMISSIONS.labels(category=payload.category).inc()
        return cast(dict[str, object], record)

    @application.get(
        "/v1/ops/feedback",
        dependencies=[Depends(_enforce_rate_limit)],
    )
    async def ops_list_feedback(
        request: Request,
        ctx: Annotated[AppContainer, Depends(get_container)],
        limit: int = 50,
    ) -> dict[str, object]:
        """List recent captured feedback entries (operator auth required)."""
        _authorize_operator(request, ctx)
        storage = ctx.store.storage
        if storage is None or not hasattr(storage, "list_feedback"):
            return {"feedback": [], "total": 0, "backend": ctx.settings.ledger_backend}
        rows = await asyncio.to_thread(storage.list_feedback, limit=max(1, min(limit, 200)))
        return {"feedback": rows, "total": len(rows), "backend": ctx.settings.ledger_backend}

    return application


app = create_app()
