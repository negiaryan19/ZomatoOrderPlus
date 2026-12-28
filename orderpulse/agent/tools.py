"""Agent tool contracts (Pydantic extra='forbid'), Strategy ActionExecutors, and OrderStore."""

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from orderpulse.agent.storage import LedgerRepository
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
from orderpulse.features.pipeline import DENSE_FEATURE_COLS

_logger = get_logger("orderpulse.agent.tools")

_NON_DELIVERED_STATUSES = frozenset({"CANCELLED", "CANCELED", "FAILED", "REJECTED", "RETURNED"})


def _clean_str(value: object, default: str) -> str:
    """Convert optional pandas/Python scalar to clean string while handling NA/NaN/NaT."""
    if value is None or bool(pd.isna(value)):
        return default
    text = str(value).strip()
    return default if text in {"", "nan", "NaN", "None", "<NA>", "NaT"} else text


def _tail_needs_sanitize(ledger_path: Path) -> bool:
    """Check in O(1) time whether a non-empty JSONL file lacks a trailing newline."""
    with ledger_path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            return False
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


def _sanitize_jsonl_tail(ledger_path: Path) -> list[dict[str, object]]:
    """Load valid JSONL dicts and atomically strip any partial/corrupt trailing records."""
    if not ledger_path.exists():
        return []
    raw_bytes = ledger_path.read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    records: list[dict[str, object]] = []
    needs_rewrite = bool(text) and not text.endswith("\n")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            needs_rewrite = True
            _logger.warning("quarantined_malformed_ledger_line", path=str(ledger_path))
            continue
        if isinstance(parsed, dict):
            records.append(cast(dict[str, object], parsed))
        else:
            needs_rewrite = True

    if needs_rewrite:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = ledger_path.with_name(f".{ledger_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        clean_body = "\n".join(json.dumps(r, default=str) for r in records)
        if clean_body:
            clean_body += "\n"
        try:
            tmp_path.write_text(clean_body, encoding="utf-8")
            tmp_path.replace(ledger_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    return records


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
    confirmed_delivered: bool = False


class OrderStore:
    """Read/write store backing order lookups, timelines, credit ledger, and escalations."""

    def __init__(
        self,
        features_df: pd.DataFrame,
        prep_logs_df: pd.DataFrame | None = None,
        rider_pings_df: pd.DataFrame | None = None,
        tickets_df: pd.DataFrame | None = None,
        ledger_path: Path | None = None,
        allow_synthetic_orders: bool = False,
        storage: LedgerRepository | None = None,
    ) -> None:
        """Index order records by ``order_id`` for O(1) async/sync lookup."""
        self.allow_synthetic_orders = allow_synthetic_orders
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

        self.gold_by_order_id: dict[str, bool] = {}
        if (
            tickets_df is not None
            and not tickets_df.empty
            and {"order_id", "is_gold_member"}.issubset(tickets_df.columns)
        ):
            membership_rows = tickets_df.dropna(subset=["order_id"]).drop_duplicates(
                subset=["order_id"], keep="last"
            )
            self.gold_by_order_id = {
                str(order_id): bool(is_gold)
                for order_id, is_gold in zip(
                    membership_rows["order_id"],
                    membership_rows["is_gold_member"],
                    strict=True,
                )
            }

        self.ledger_path = ledger_path
        self.storage = storage
        self._ledger_lock = threading.Lock()
        self.credit_ledger: list[dict[str, object]] = []
        self._credit_ops: dict[str, ActionResult] = {}
        self._committed_ops: dict[str, dict[str, object]] = {}
        self._order_credit_total: dict[str, int] = {}
        initial_ledger: list[dict[str, object]] = []
        if storage is not None:
            if ledger_path is not None and ledger_path.exists():
                legacy_entries = _sanitize_jsonl_tail(ledger_path)
                storage.import_legacy_entries_once(
                    f"jsonl_imported:{ledger_path.resolve()}",
                    legacy_entries,
                )
            initial_ledger = storage.load_ledger()
        elif ledger_path is not None and ledger_path.exists():
            initial_ledger = _sanitize_jsonl_tail(ledger_path)
        for ledger_rec in initial_ledger:
            self._append_ledger_memory(ledger_rec)
        self.escalations: list[dict[str, object]] = (
            storage.list_escalations(limit=500) if storage is not None else []
        )
        self.notifications: list[dict[str, object]] = []

    @classmethod
    def from_processed_dir(
        cls,
        processed_dir: Path,
        ledger_path: Path | None = None,
        allow_synthetic_orders: bool = False,
        storage: LedgerRepository | None = None,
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
            allow_synthetic_orders=allow_synthetic_orders,
            storage=storage,
        )

    def verify_order_ownership(self, order_id: str, customer_id: str) -> tuple[bool, str]:
        """Verify ``order_id`` exists in store and belongs to ``customer_id``."""
        rec = self.features_by_id.get(order_id)
        if rec is None:
            if self.allow_synthetic_orders:
                return True, "synthetic_allowed"
            return False, "unknown_order"
        stored_customer = _clean_str(rec.get("customer_id"), "")
        if stored_customer != customer_id:
            return False, "customer_ownership_mismatch"
        return True, "ok"

    def get_order_features(self, order_id: str) -> OrderFeatures:
        """Build typed ``OrderFeatures`` for ``order_id``."""
        rec = self.features_by_id.get(order_id)
        if rec is None:
            if not self.allow_synthetic_orders:
                raise KeyError(f"Unknown order_id: {order_id}")
            return OrderFeatures(
                order_id=order_id,
                order_placed_at=datetime.now(UTC),
                distance_km=4.0,
            )
        precomputed_dense: list[float] | None = None
        if all(col in rec for col in DENSE_FEATURE_COLS):
            vals = [to_float(rec.get(col), float("nan")) for col in DENSE_FEATURE_COLS]
            if all(v == v for v in vals):
                precomputed_dense = vals

        city_type_val = _clean_str(rec.get("city_type"), "Metropolitan")
        if city_type_val not in {"Metropolitan", "Urban", "Semi-Urban", "unknown"}:
            city_type_val = "unknown"
        traffic_val = _clean_str(rec.get("traffic_density"), "Medium")
        if traffic_val not in {"Low", "Medium", "High", "Jam", "unknown"}:
            traffic_val = "unknown"

        raw_placed = rec.get("order_placed_at")
        placed_dt = (
            datetime.now(UTC)
            if raw_placed is None or bool(pd.isna(raw_placed))
            else pd.Timestamp(str(raw_placed)).to_pydatetime()
        )
        return OrderFeatures(
            order_id=order_id,
            restaurant_id=_clean_str(rec.get("restaurant_id"), "unknown"),
            zone_id=_clean_str(rec.get("zone_id"), "unknown"),
            rider_id=_clean_str(rec.get("rider_id"), "unknown"),
            order_placed_at=placed_dt,
            distance_km=to_float(rec.get("distance_km"), 3.5),
            city=_clean_str(rec.get("city"), "Bengaluru"),
            city_type=cast(
                "Literal['Metropolitan', 'Urban', 'Semi-Urban', 'unknown']",
                city_type_val,
            ),
            weather=_clean_str(rec.get("weather"), "Sunny"),
            traffic_density=cast(
                "Literal['Low', 'Medium', 'High', 'Jam', 'unknown']",
                traffic_val,
            ),
            vehicle_type=_clean_str(rec.get("vehicle_type"), "motorcycle"),
            is_festival=bool(rec.get("is_festival", False)),
            multiple_deliveries=to_int(rec.get("multiple_deliveries"), 0),
            order_value_inr=to_float(rec.get("order_value_inr"), 380.0),
            kitchen_note=_clean_str(rec.get("kitchen_note"), ""),
            dense_features=precomputed_dense,
        )

    def get_timeline(self, order_id: str) -> OrderTimeline:
        """Return ``OrderTimeline`` for ``order_id`` with lifecycle-derived status."""
        rec = self.features_by_id.get(order_id)
        if rec is None:
            if not self.allow_synthetic_orders:
                raise KeyError(f"Unknown order_id: {order_id}")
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
                confirmed_delivered=False,
            )
        cust_id = _clean_str(rec.get("customer_id"), "CUS-00000000")
        prep = self.prep_by_id.get(order_id, {})
        ping = self.last_ping_by_id.get(order_id, {})
        ready_str = _clean_str(prep.get("food_ready_at"), "") or None
        acc_str = _clean_str(prep.get("accepted_at"), "") or None
        picked_str = _clean_str(rec.get("picked_up_at"), "") or None
        ping_ts_str = _clean_str(ping.get("ping_ts"), "") or None
        last_speed = ping.get("speed_kmph")
        last_speed_val = (
            None if last_speed is None or bool(pd.isna(last_speed)) else to_float(last_speed)
        )

        status_upper = _clean_str(rec.get("order_status"), "").upper()
        in_transit_val = False
        explicit_in_transit = rec.get("in_transit")
        if explicit_in_transit is not None and not bool(pd.isna(explicit_in_transit)):
            in_transit_val = bool(explicit_in_transit)
        elif status_upper:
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

        raw_actual_deliv = rec.get("actual_delivery_min")
        has_recorded_deliv_min = (
            raw_actual_deliv is not None
            and not bool(pd.isna(raw_actual_deliv))
            and to_int(raw_actual_deliv, 0) > 0
        )
        actual_deliv = to_int(raw_actual_deliv, 0 if in_transit_val else 30)
        delivered_at_present = (
            "delivered_at" in rec
            and rec.get("delivered_at") is not None
            and not bool(pd.isna(rec.get("delivered_at")))
        )
        confirmed_delivered = (
            not in_transit_val
            and status_upper not in _NON_DELIVERED_STATUSES
            and (status_upper == "DELIVERED" or delivered_at_present or has_recorded_deliv_min)
        )

        raw_gold = rec.get("is_gold_member")
        is_gold_at_order = (
            self.gold_by_order_id.get(order_id, False)
            if raw_gold is None or bool(pd.isna(raw_gold))
            else bool(raw_gold)
        )

        return OrderTimeline(
            order_id=order_id,
            customer_id=cust_id,
            is_gold_member=is_gold_at_order,
            order_value_inr=to_float(rec.get("order_value_inr"), 380.0),
            refund_count_30d=to_float(rec.get("refund_count_30d"), 0.0),
            promised_eta_min=to_int(rec.get("promised_eta_min"), 30),
            actual_delivery_min=actual_deliv,
            delay_min=to_int(rec.get("delay_min"), 0),
            placed_at=_clean_str(rec.get("order_placed_at"), ""),
            accepted_at=acc_str,
            food_ready_at=ready_str,
            picked_up_at=picked_str,
            last_ping_ts=ping_ts_str,
            last_speed_kmph=last_speed_val,
            kitchen_note=_clean_str(rec.get("kitchen_note"), ""),
            zone_density_60m=to_float(rec.get("zone_density_60m"), 0.0),
            in_transit=in_transit_val,
            confirmed_delivered=confirmed_delivered,
        )

    def _index_committed_op(self, op_id: str, ledger_rec: dict[str, object]) -> None:
        """Index committed decision and ActionResult for idempotent same-key replay."""
        credit_amt = to_int(ledger_rec.get("credit_inr"), 0)
        action_res = ActionResult(
            status="EXECUTED",
            final_credit_inr=credit_amt,
            ledger_id=str(ledger_rec.get("ledger_id", "")),
        )
        self._credit_ops[op_id] = action_res
        raw_clauses = ledger_rec.get("clauses")
        clauses = (
            [str(c) for c in raw_clauses]
            if isinstance(raw_clauses, list) and raw_clauses
            else ["CX-REF-2.3"]
        )
        lang_raw = str(ledger_rec.get("language", "en"))
        lang = "hinglish" if lang_raw == "hinglish" else "en"
        self._committed_ops[op_id] = {
            "decision": {
                "action": str(ledger_rec.get("action", "ISSUE_CREDIT")),
                "credit_inr": credit_amt,
                "policy_clauses": clauses,
                "customer_message": str(
                    ledger_rec.get("customer_message")
                    or f"Wallet credit of ₹{credit_amt} has already been applied for this order."
                ),
                "language": lang,
                "reasoning_summary": str(
                    ledger_rec.get("reasoning_summary")
                    or "Idempotent replay of committed wallet credit operation."
                ),
            },
            "action_result": action_res.model_dump(),
        }

    def _append_ledger_memory(self, entry: dict[str, object]) -> None:
        self.credit_ledger.append(entry)
        credit_amt = to_int(entry.get("credit_inr"), 0)
        oid = str(entry.get("order_id", ""))
        if oid and credit_amt > 0:
            self._order_credit_total[oid] = self._order_credit_total.get(oid, 0) + credit_amt
        op_id = entry.get("operation_id")
        is_operator_credit = str(entry.get("action", "")) == "OPERATOR_CREDIT" or (
            isinstance(op_id, str) and op_id.startswith("esc:")
        )
        if isinstance(op_id, str) and op_id and not is_operator_credit:
            self._index_committed_op(op_id, entry)

    def record_ledger_entry(self, entry: dict[str, object]) -> bool:
        """Persist a credit ledger record atomically; return ``False`` on duplicate ``operation_id``."""
        with self._ledger_lock:
            if self.storage is not None:
                inserted = self.storage.append_ledger_entry(entry)
                if inserted:
                    self._append_ledger_memory(entry)
                return inserted
            if self.ledger_path is not None:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                if self.ledger_path.exists() and _tail_needs_sanitize(self.ledger_path):
                    _sanitize_jsonl_tail(self.ledger_path)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
            self._append_ledger_memory(entry)
            return True

    def _hydrate_committed_op(self, operation_id: str) -> None:
        if self.storage is None or operation_id in self._credit_ops:
            return
        entry = self.storage.get_committed_entry(operation_id)
        if entry is None:
            return
        if str(entry.get("action", "")) == "OPERATOR_CREDIT" or operation_id.startswith("esc:"):
            return
        self._index_committed_op(operation_id, entry)

    def get_committed_credit(self, operation_id: str) -> ActionResult | None:
        """Return prior committed ``ActionResult`` if ``operation_id`` already recorded a credit."""
        self._hydrate_committed_op(operation_id)
        return self._credit_ops.get(operation_id)

    def get_committed_operation(self, operation_id: str) -> dict[str, object] | None:
        """Return stored decision + ``ActionResult`` payload for idempotent retry replay."""
        self._hydrate_committed_op(operation_id)
        return self._committed_ops.get(operation_id)

    def get_order_credit_total(self, order_id: str) -> int:
        """Return total INR credit already committed to ``order_id``."""
        if self.storage is not None:
            return self.storage.get_order_credit_total(order_id)
        return self._order_credit_total.get(order_id, 0)

    def record_escalation(self, ticket: dict[str, object]) -> None:
        """Persist a pending HITL escalation ticket and record it in memory."""
        created = str(ticket.get("created_at") or ticket.get("ts") or datetime.now(UTC).isoformat())
        normalized: dict[str, object] = {
            **ticket,
            "status": str(ticket.get("status", "PENDING")),
            "created_at": created,
            "ts": created,
            "resolved_at": ticket.get("resolved_at"),
            "resolution_action": ticket.get("resolution_action"),
            "approved_credit_inr": to_int(ticket.get("approved_credit_inr"), 0),
            "operator_id": ticket.get("operator_id"),
            "operator_note": ticket.get("operator_note"),
        }
        with self._ledger_lock:
            if self.storage is not None:
                self.storage.create_escalation(normalized)
            self.escalations.append(normalized)

    def list_escalations(
        self,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        """List escalation tickets newest-first, optionally filtered by status."""
        if self.storage is not None:
            return self.storage.list_escalations(status=status, limit=limit)
        safe_limit = max(1, min(int(limit), 500))
        with self._ledger_lock:
            items = list(reversed(self.escalations))
        if status:
            target = status.upper()
            items = [it for it in items if str(it.get("status", "PENDING")).upper() == target]
        return items[:safe_limit]

    def resolve_escalation(
        self,
        ticket_id: str,
        resolution_action: str,
        approved_credit_inr: int,
        operator_id: str,
        note: str = "",
    ) -> dict[str, object]:
        """Atomically resolve a ``PENDING`` escalation ticket and optionally commit operator credit."""
        with self._ledger_lock:
            if self.storage is not None:
                updated, ledger_entry = self.storage.resolve_escalation(
                    ticket_id=ticket_id,
                    resolution_action=resolution_action,
                    approved_credit_inr=approved_credit_inr,
                    operator_id=operator_id,
                    note=note,
                )
                if ledger_entry is not None:
                    self._append_ledger_memory(ledger_entry)
                for idx, existing in enumerate(self.escalations):
                    if str(existing.get("escalation_ticket_id")) == ticket_id:
                        self.escalations[idx] = updated
                        break
                else:
                    self.escalations.append(updated)
                return updated

            target_idx: int | None = None
            for idx, existing in enumerate(self.escalations):
                if str(existing.get("escalation_ticket_id")) == ticket_id:
                    target_idx = idx
                    break
            if target_idx is None:
                raise KeyError(f"Escalation ticket not found: {ticket_id}")
            current = self.escalations[target_idx]
            if str(current.get("status", "PENDING")) != "PENDING":
                raise ValueError(f"Escalation ticket {ticket_id} is already resolved")

            now_iso = datetime.now(UTC).isoformat()
            updated = {
                **current,
                "status": "RESOLVED",
                "resolved_at": now_iso,
                "resolution_action": resolution_action,
                "approved_credit_inr": approved_credit_inr,
                "operator_id": operator_id,
                "operator_note": note,
            }
            if resolution_action == "APPROVE_CREDIT" and approved_credit_inr > 0:
                ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
                entry: dict[str, object] = {
                    "ledger_id": ledger_id,
                    "operation_id": f"esc:{ticket_id}",
                    "escalation_ticket_id": ticket_id,
                    "order_id": str(current.get("order_id", "")),
                    "action": "OPERATOR_CREDIT",
                    "credit_inr": approved_credit_inr,
                    "clauses": current.get("clauses", []),
                    "operator_id": operator_id,
                    "reasoning_summary": note or f"Approved by {operator_id} via HITL queue",
                    "ts": now_iso,
                }
                if self.ledger_path is not None:
                    self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                    if self.ledger_path.exists() and _tail_needs_sanitize(self.ledger_path):
                        _sanitize_jsonl_tail(self.ledger_path)
                    with self.ledger_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, default=str) + "\n")
                self._append_ledger_memory(entry)
            self.escalations[target_idx] = updated
            return updated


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
        expected_customer_id: str | None = None,
    ) -> ActionResult:
        """Persist bounded wallet credit idempotently after existence, ownership, and cap checks."""
        if expected_customer_id is not None:
            ok, reason = self.store.verify_order_ownership(order_id, expected_customer_id)
            if not ok:
                _logger.warning(
                    "credit_rejected_ownership_or_missing",
                    order_id=order_id,
                    reason=reason,
                )
                return ActionResult(status="SKIPPED", final_credit_inr=0)
        elif not self.store.allow_synthetic_orders and order_id not in self.store.features_by_id:
            _logger.warning("credit_rejected_unknown_order", order_id=order_id)
            return ActionResult(status="SKIPPED", final_credit_inr=0)

        if operation_id is not None:
            existing = self.store.get_committed_credit(operation_id)
            if existing is not None:
                return existing

        if (
            order_id in self.store.features_by_id
            and not self.store.get_timeline(order_id).confirmed_delivered
        ):
            _logger.warning("credit_rejected_unconfirmed_delivery", order_id=order_id)
            return ActionResult(status="SKIPPED", final_credit_inr=0)

        if self.store.get_order_credit_total(order_id) > 0:
            _logger.warning("duplicate_order_credit_blocked", order_id=order_id)
            return ActionResult(status="SKIPPED", final_credit_inr=0)

        ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
        entry: dict[str, object] = {
            "ledger_id": ledger_id,
            "order_id": order_id,
            "action": "ISSUE_CREDIT",
            "credit_inr": decision.credit_inr,
            "clauses": decision.policy_clauses,
            "customer_message": decision.customer_message,
            "language": decision.language,
            "reasoning_summary": decision.reasoning_summary,
            "ts": datetime.now(UTC).isoformat(),
        }
        if operation_id is not None:
            entry["operation_id"] = operation_id
        inserted = self.store.record_ledger_entry(entry)
        if not inserted and operation_id is not None:
            committed = self.store.get_committed_credit(operation_id)
            if committed is not None:
                return committed
            return ActionResult(status="SKIPPED", final_credit_inr=0)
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
        self.store.record_escalation(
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
        extra_filters: dict[str, str] | None = None,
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
        if extra_filters:
            # Allow only trusted internal metadata keys (never arbitrary section bypass)
            for key in ("delay_min", "in_transit", "order_value_inr", "refund_count_30d"):
                if key in extra_filters and str(extra_filters[key]).strip() != "":
                    filters[key] = str(extra_filters[key])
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
        expected_customer_id: str | None = None,
    ) -> ActionResult:
        """Tool 4: Validate action arguments, ownership, clauses, and dispatch to ``ActionExecutor``."""
        args = ExecuteResolutionActionArgs(
            order_id=order_id,
            action=cast("Literal['NOTIFY', 'ISSUE_CREDIT', 'REROUTE_ALERT', 'ESCALATE']", action),
            credit_inr=credit_inr,
            message=message,
            clause_ids=clause_ids,
        )
        known_clauses = getattr(self.retriever, "known_clause_ids", None)
        if known_clauses and any(cid not in known_clauses for cid in args.clause_ids):
            raise ValueError("Unverified policy clause IDs supplied to execute_resolution_action")

        if expected_customer_id is not None:
            ok, reason = self.store.verify_order_ownership(args.order_id, expected_customer_id)
            if not ok:
                _logger.warning(
                    "execute_action_rejected_ownership_or_missing",
                    order_id=args.order_id,
                    reason=reason,
                )
                return ActionResult(status="SKIPPED", final_credit_inr=0)
        elif (
            args.action == "ISSUE_CREDIT"
            and not self.store.allow_synthetic_orders
            and args.order_id not in self.store.features_by_id
        ):
            return ActionResult(status="SKIPPED", final_credit_inr=0)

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
        if isinstance(executor, IssueCredit):
            return await executor.execute(
                decision,
                args.order_id,
                operation_id=operation_id,
                expected_customer_id=expected_customer_id,
            )
        return await executor.execute(decision, args.order_id)
