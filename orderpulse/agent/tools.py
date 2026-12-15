"""Agent tool contracts (Pydantic extra='forbid'), Strategy ActionExecutors, and OrderStore."""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import ActionExecutor, Predictor, Retriever
from orderpulse.core.schemas import (
    ActionResult,
    OrderFeatures,
    PolicyChunk,
    ResolutionDecision,
    RiskPrediction,
    to_float,
    to_int,
)

_logger = get_logger("orderpulse.agent.tools")


class PredictOrderRiskArgs(BaseModel):
    """Pydantic argument schema for ``predict_order_risk``."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")


class SearchZomatoPolicyRagArgs(BaseModel):
    """Pydantic argument schema for ``search_zomato_policy_rag``."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    query: str = Field(min_length=1, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"] | None = None
    is_gold: bool = False


class ExecuteResolutionActionArgs(BaseModel):
    """Pydantic argument schema for ``execute_resolution_action``."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")
    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500)
    message: str = Field(min_length=1, max_length=600)
    clause_ids: list[str] = Field(min_length=1)


class GetOrderTimelineArgs(BaseModel):
    """Pydantic argument schema for ``get_order_timeline``."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    order_id: str = Field(pattern=r"^ZMT-[A-Z]+-\d{8}-\d{6}$")


class OrderTimeline(BaseModel):
    """Structured lifecycle timeline retrieved for an order."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    order_id: str
    customer_id: str
    is_gold_member: bool
    order_value_inr: float
    refund_count_30d: float
    promised_eta_min: int
    actual_delivery_min: int
    delay_min: int
    placed_at: str
    accepted_at: str | None = None
    food_ready_at: str | None = None
    picked_up_at: str | None = None
    last_ping_ts: str | None = None
    last_speed_kmph: float | None = None
    kitchen_note: str = ""
    zone_density_60m: float = 0.0
    in_transit: bool = False


class OrderStore:
    """Read/write store backing order lookups, timelines, credit ledger, and escalations."""

    def __init__(
        self,
        features_df: pd.DataFrame,
        prep_logs_df: pd.DataFrame | None = None,
        rider_pings_df: pd.DataFrame | None = None,
        tickets_df: pd.DataFrame | None = None,
        ledger_path: Path | None = None,
    ) -> None:
        """Index order records by ``order_id`` for O(1) async/sync lookup."""
        self.features_by_id: dict[str, dict[str, object]] = {}
        for rec in features_df.to_dict(orient="records"):
            oid = str(rec["order_id"])
            self.features_by_id[oid] = {str(k): v for k, v in rec.items()}

        self.prep_by_id: dict[str, dict[str, object]] = {}
        if prep_logs_df is not None and not prep_logs_df.empty:
            for rec in prep_logs_df.to_dict(orient="records"):
                self.prep_by_id[str(rec["order_id"])] = {str(k): v for k, v in rec.items()}

        self.last_ping_by_id: dict[str, dict[str, object]] = {}
        if rider_pings_df is not None and not rider_pings_df.empty:
            latest_pings = rider_pings_df.sort_values("ping_ts").drop_duplicates(
                subset=["order_id"], keep="last"
            )
            for rec in latest_pings.to_dict(orient="records"):
                self.last_ping_by_id[str(rec["order_id"])] = {str(k): v for k, v in rec.items()}

        self.gold_customers: set[str] = set()
        if tickets_df is not None and not tickets_df.empty and "is_gold_member" in tickets_df:
            gold_rows = tickets_df.loc[tickets_df["is_gold_member"].astype(bool), "customer_id"]
            self.gold_customers = set(gold_rows.astype(str))

        self.ledger_path = ledger_path
        self.credit_ledger: list[dict[str, object]] = []
        self._credit_ops: dict[str, ActionResult] = {}
        if ledger_path is not None and ledger_path.exists():
            for raw in ledger_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                self.credit_ledger.append(rec)
                op_id = rec.get("operation_id")
                if isinstance(op_id, str) and op_id:
                    self._credit_ops[op_id] = ActionResult(
                        status="EXECUTED",
                        final_credit_inr=to_int(rec.get("credit_inr"), 0),
                        ledger_id=str(rec.get("ledger_id", "")),
                    )
        self.escalations: list[dict[str, object]] = []
        self.notifications: list[dict[str, object]] = []

    @classmethod
    def from_processed_dir(
        cls, processed_dir: Path, ledger_path: Path | None = None
    ) -> "OrderStore":
        """Construct ``OrderStore`` from Parquet files in ``data/processed/``."""
        features = pd.read_parquet(processed_dir / "features.parquet")
        prep_path = processed_dir / "prep_logs.parquet"
        pings_path = processed_dir / "rider_pings.parquet"
        tickets_path = processed_dir / "tickets.parquet"

        prep_df = pd.read_parquet(prep_path) if prep_path.exists() else None
        pings_df = pd.read_parquet(pings_path) if pings_path.exists() else None
        tickets_df = pd.read_parquet(tickets_path) if tickets_path.exists() else None
        return cls(
            features_df=features,
            prep_logs_df=prep_df,
            rider_pings_df=pings_df,
            tickets_df=tickets_df,
            ledger_path=ledger_path,
        )

    def get_order_features(self, order_id: str) -> OrderFeatures:
        """Build typed ``OrderFeatures`` for ``order_id`` (with safe fallback for synthetic IDs)."""
        rec = self.features_by_id.get(order_id)
        if rec is None:
            return OrderFeatures(
                order_id=order_id,
                order_placed_at=datetime.now(UTC),
                distance_km=4.0,
            )
        return OrderFeatures(
            order_id=order_id,
            restaurant_id=str(rec.get("restaurant_id", "unknown")),
            zone_id=str(rec.get("zone_id", "unknown")),
            rider_id=str(rec.get("rider_id", "unknown")),
            order_placed_at=pd.Timestamp(str(rec["order_placed_at"])).to_pydatetime(),
            distance_km=to_float(rec.get("distance_km"), 3.5),
            city=str(rec.get("city", "Bengaluru")),
            city_type=cast(
                "Literal['Metropolitan', 'Urban', 'Semi-Urban', 'unknown']",
                str(rec.get("city_type", "Metropolitan")),
            ),
            weather=str(rec.get("weather", "Sunny")),
            traffic_density=cast(
                "Literal['Low', 'Medium', 'High', 'Jam', 'unknown']",
                str(rec.get("traffic_density", "Medium")),
            ),
            vehicle_type=str(rec.get("vehicle_type", "motorcycle")),
            is_festival=bool(rec.get("is_festival", False)),
            multiple_deliveries=to_int(rec.get("multiple_deliveries"), 0),
            order_value_inr=to_float(rec.get("order_value_inr"), 380.0),
            kitchen_note=str(rec.get("kitchen_note", "")),
        )

    def get_timeline(self, order_id: str) -> OrderTimeline:
        """Return ``OrderTimeline`` for ``order_id`` with lifecycle-derived ``in_transit``."""
        rec = self.features_by_id.get(order_id)
        if rec is None:
            return OrderTimeline(
                order_id=order_id,
                customer_id="CUS-00000000",
                is_gold_member=False,
                order_value_inr=380.0,
                refund_count_30d=0.0,
                promised_eta_min=30,
                actual_delivery_min=0,
                delay_min=0,
                placed_at=datetime.now(UTC).isoformat(),
                in_transit=True,
            )
        cust_id = str(rec.get("customer_id", "CUS-00000000"))
        prep = self.prep_by_id.get(order_id, {})
        ping = self.last_ping_by_id.get(order_id, {})
        ready_raw = prep.get("food_ready_at")
        ready_str = None if ready_raw is None or pd.isna(ready_raw) else str(ready_raw)
        acc_raw = prep.get("accepted_at")
        acc_str = None if acc_raw is None or pd.isna(acc_raw) else str(acc_raw)
        last_speed = ping.get("speed_kmph")

        in_transit_val = False
        explicit_in_transit = rec.get("in_transit")
        if explicit_in_transit is not None and not pd.isna(explicit_in_transit):
            in_transit_val = bool(explicit_in_transit)
        elif (
            "order_status" in rec
            and rec.get("order_status") is not None
            and not pd.isna(rec.get("order_status"))
        ):
            status_upper = str(rec["order_status"]).strip().upper()
            in_transit_val = status_upper in {
                "PLACED",
                "ACCEPTED",
                "PREPARING",
                "READY",
                "PICKED_UP",
                "IN_TRANSIT",
            }
        elif "delivered_at" in rec:
            deliv_raw = rec.get("delivered_at")
            in_transit_val = deliv_raw is None or bool(pd.isna(deliv_raw))
        else:
            actual_raw = rec.get("actual_delivery_min")
            in_transit_val = actual_raw is None or bool(pd.isna(actual_raw))

        return OrderTimeline(
            order_id=order_id,
            customer_id=cust_id,
            is_gold_member=cust_id in self.gold_customers,
            order_value_inr=to_float(rec.get("order_value_inr"), 380.0),
            refund_count_30d=to_float(rec.get("refund_count_30d"), 0.0),
            promised_eta_min=to_int(rec.get("promised_eta_min"), 30),
            actual_delivery_min=to_int(rec.get("actual_delivery_min"), 0 if in_transit_val else 30),
            delay_min=to_int(rec.get("delay_min"), 0),
            placed_at=str(rec.get("order_placed_at", "")),
            accepted_at=acc_str,
            food_ready_at=ready_str,
            picked_up_at=str(rec.get("picked_up_at")) if rec.get("picked_up_at") else None,
            last_ping_ts=str(ping.get("ping_ts")) if ping.get("ping_ts") else None,
            last_speed_kmph=None if last_speed is None else to_float(last_speed),
            kitchen_note=str(rec.get("kitchen_note", "")),
            zone_density_60m=to_float(rec.get("zone_density_60m"), 0.0),
            in_transit=in_transit_val,
        )

    def record_ledger_entry(self, entry: dict[str, object]) -> None:
        """Append credit/escalation record to JSONL ledger file (if configured) then memory."""
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        self.credit_ledger.append(entry)
        op_id = entry.get("operation_id")
        if isinstance(op_id, str) and op_id:
            self._credit_ops[op_id] = ActionResult(
                status="EXECUTED",
                final_credit_inr=to_int(entry.get("credit_inr"), 0),
                ledger_id=str(entry.get("ledger_id", "")),
            )

    def get_committed_credit(self, operation_id: str) -> ActionResult | None:
        """Return prior committed ``ActionResult`` if ``operation_id`` already recorded a credit."""
        return self._credit_ops.get(operation_id)


class NotifyCustomer:
    """Strategy executor sending a proactive customer notification."""

    def __init__(self, store: OrderStore) -> None:
        """Initialize with shared ``OrderStore``."""
        self.store = store

    async def execute(self, decision: ResolutionDecision, order_id: str) -> ActionResult:
        """Record proactive notification without disbursing wallet credit."""
        self.store.notifications.append(
            {
                "order_id": order_id,
                "action": "NOTIFY",
                "message": decision.customer_message,
                "clauses": decision.policy_clauses,
                "ts": datetime.now(UTC).isoformat(),
            }
        )
        return ActionResult(status="EXECUTED", final_credit_inr=0)


class IssueCredit:
    """Strategy executor recording a bounded Zomato wallet credit into the ledger."""

    def __init__(self, store: OrderStore) -> None:
        """Initialize with shared ``OrderStore``."""
        self.store = store

    async def execute(
        self,
        decision: ResolutionDecision,
        order_id: str,
        operation_id: str | None = None,
    ) -> ActionResult:
        """Persist bounded wallet credit idempotently to append-only ledger."""
        if operation_id is not None:
            existing = self.store.get_committed_credit(operation_id)
            if existing is not None:
                return existing
        ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
        entry: dict[str, object] = {
            "ledger_id": ledger_id,
            "order_id": order_id,
            "action": "ISSUE_CREDIT",
            "credit_inr": decision.credit_inr,
            "clauses": decision.policy_clauses,
            "ts": datetime.now(UTC).isoformat(),
        }
        if operation_id is not None:
            entry["operation_id"] = operation_id
        self.store.record_ledger_entry(entry)
        return ActionResult(
            status="EXECUTED",
            final_credit_inr=decision.credit_inr,
            ledger_id=ledger_id,
        )


class RerouteAlert:
    """Strategy executor dispatching a rider re-route / zone rebalance alert."""

    def __init__(self, store: OrderStore) -> None:
        """Initialize with shared ``OrderStore``."""
        self.store = store

    async def execute(self, decision: ResolutionDecision, order_id: str) -> ActionResult:
        """Record ops re-route alert and customer update."""
        self.store.notifications.append(
            {
                "order_id": order_id,
                "action": "REROUTE_ALERT",
                "message": decision.customer_message,
                "clauses": decision.policy_clauses,
                "ts": datetime.now(UTC).isoformat(),
            }
        )
        return ActionResult(status="EXECUTED", final_credit_inr=0)


class EscalateToHuman:
    """Strategy executor routing high-value, abusive, or ambiguous cases to CX Ops."""

    def __init__(self, store: OrderStore) -> None:
        """Initialize with shared ``OrderStore``."""
        self.store = store

    async def execute(self, decision: ResolutionDecision, order_id: str) -> ActionResult:
        """Create human escalation ticket with zero autonomous credit."""
        ticket_id = f"ESC-{uuid.uuid4().hex[:10].upper()}"
        self.store.escalations.append(
            {
                "escalation_ticket_id": ticket_id,
                "order_id": order_id,
                "action": "ESCALATE",
                "clauses": decision.policy_clauses,
                "reasoning": decision.reasoning_summary,
                "ts": datetime.now(UTC).isoformat(),
            }
        )
        return ActionResult(
            status="ESCALATED",
            final_credit_inr=0,
            escalation_ticket_id=ticket_id,
        )


class AgentToolkit:
    """Validated async tool suite bound to Predictor, Retriever, and Strategy executors."""

    def __init__(
        self,
        predictor: Predictor,
        retriever: Retriever,
        store: OrderStore,
    ) -> None:
        """Initialize toolkit dependencies and ActionExecutor strategy map."""
        self.predictor = predictor
        self.retriever = retriever
        self.store = store
        self.executors: dict[str, ActionExecutor] = {
            "NOTIFY": NotifyCustomer(store),
            "ISSUE_CREDIT": IssueCredit(store),
            "REROUTE_ALERT": RerouteAlert(store),
            "ESCALATE": EscalateToHuman(store),
        }

    async def predict_order_risk(self, order_id: str) -> RiskPrediction:
        """Tool 1: Validate ``order_id`` and score calibrated risk via ``OrderPulseNet``."""
        args = PredictOrderRiskArgs(order_id=order_id)
        features = self.store.get_order_features(args.order_id)
        return await self.predictor.predict(features)

    async def search_zomato_policy_rag(
        self,
        query: str,
        k: int = 5,
        section: str | None = None,
        is_gold: bool = False,
    ) -> list[PolicyChunk]:
        """Tool 2: Validate args and run hybrid FAISS+BM25 policy clause retrieval."""
        args = SearchZomatoPolicyRagArgs(
            query=query,
            k=k,
            section=cast(
                "Literal['refund', 'delay', 'cold_food', 'gold', 'fraud', 'escalation'] | None",
                section,
            ),
            is_gold=is_gold,
        )
        filters: dict[str, str] = {}
        if args.section is not None:
            filters["section"] = args.section
        if args.is_gold:
            filters["is_gold"] = "true"
        return await self.retriever.search(args.query, k=args.k, filters=filters or None)

    async def get_order_timeline(self, order_id: str) -> OrderTimeline:
        """Tool 3: Validate ``order_id`` and return kitchen/rider/ETA lifecycle timeline."""
        args = GetOrderTimelineArgs(order_id=order_id)
        return self.store.get_timeline(args.order_id)

    async def execute_resolution_action(
        self,
        order_id: str,
        action: str,
        credit_inr: int,
        message: str,
        clause_ids: list[str],
        language: str = "en",
        reasoning_summary: str = "Policy-verified execution.",
        operation_id: str | None = None,
    ) -> ActionResult:
        """Tool 4: Validate action arguments and dispatch to matching ``ActionExecutor``."""
        args = ExecuteResolutionActionArgs(
            order_id=order_id,
            action=cast("Literal['NOTIFY', 'ISSUE_CREDIT', 'REROUTE_ALERT', 'ESCALATE']", action),
            credit_inr=credit_inr,
            message=message,
            clause_ids=clause_ids,
        )
        safe_msg = (
            args.message
            if len(args.message) >= 20
            else f"{args.message} Thank you for ordering with Zomato."
        )
        decision = ResolutionDecision(
            action=args.action,
            credit_inr=args.credit_inr,
            policy_clauses=args.clause_ids,
            customer_message=safe_msg[:600],
            language="hinglish" if language == "hinglish" else "en",
            reasoning_summary=reasoning_summary[:300],
        )
        executor = self.executors[args.action]
        if isinstance(executor, IssueCredit) and operation_id is not None:
            return await executor.execute(decision, args.order_id, operation_id=operation_id)
        return await executor.execute(decision, args.order_id)
