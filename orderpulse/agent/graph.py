"""LangGraph resolution workflow: intake -> investigate -> retrieve -> decide -> guardrail -> execute."""

import asyncio
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import cast

from langgraph.graph import END, START, StateGraph

from orderpulse.agent.guardrails import (
    InjectionGuard,
    append_audit_log,
    apply_guardrails,
    deterministic_fallback,
    parse_and_validate_decision,
    sanitize_untrusted_context_text,
    validate_tool_call_args,
)
from orderpulse.agent.prompts import SYSTEM_PROMPT_V3, detect_language, wrap_customer_message
from orderpulse.agent.state import AgentState
from orderpulse.agent.tools import AgentToolkit
from orderpulse.core.logging import get_logger, mask_pii, set_trace_id
from orderpulse.core.protocols import LLMClient
from orderpulse.core.schemas import (
    ActionResult,
    Message,
    PolicyChunk,
    ResolutionDecision,
    to_float,
    to_int,
)
from orderpulse.persistence.postgres import (
    PostgresLedgerRepository,
    canonical_request_fingerprint,
)

_logger = get_logger("orderpulse.agent.graph")


class ResolutionAgentGraph:
    """Compiled LangGraph state machine orchestrating guarded order resolution."""

    def __init__(
        self,
        toolkit: AgentToolkit,
        llm_client: LLMClient,
        injection_guard: InjectionGuard,
        known_clause_ids: set[str],
        audit_log_path: Path,
        llm_timeout_seconds: float = 2.5,
        max_steps: int = 6,
    ) -> None:
        """Build and compile the LangGraph ``StateGraph``."""
        self.toolkit = toolkit
        self.llm_client = llm_client
        self.injection_guard = injection_guard
        self.known_clause_ids = known_clause_ids
        self.audit_log_path = audit_log_path
        self.llm_timeout_seconds = llm_timeout_seconds
        self.max_steps = max_steps
        self.idempotency_lease_seconds = 30
        self._app = self._build_graph().compile()

    def _build_graph(self) -> StateGraph[AgentState]:
        """Wire the 6 agent nodes and conditional short-circuit on prompt injection."""
        graph: StateGraph[AgentState] = StateGraph(AgentState)
        graph.add_node("intake", self._node_intake)
        graph.add_node("investigate", self._node_investigate)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("decide", self._node_decide)
        graph.add_node("guardrail", self._node_guardrail)
        graph.add_node("execute", self._node_execute)

        graph.add_edge(START, "intake")
        graph.add_conditional_edges(
            "intake",
            lambda st: "execute" if st.get("injection_blocked") else "investigate",
            {"execute": "execute", "investigate": "investigate"},
        )
        graph.add_edge("investigate", "retrieve")
        graph.add_edge("retrieve", "decide")
        graph.add_edge("decide", "guardrail")
        graph.add_edge("guardrail", "execute")
        graph.add_edge("execute", END)
        return graph

    async def _node_intake(self, state: AgentState) -> dict[str, object]:
        """Validate input message against injection guard before LLM or tools run."""
        msg = state.get("customer_message", "")
        trace_id = state.get("trace_id") or f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(trace_id)

        blocked, flags = await self.injection_guard.acheck(msg)
        lang = detect_language(msg)
        steps = int(state.get("step_count", 0)) + 1

        if blocked:
            esc = ResolutionDecision(
                action="ESCALATE",
                credit_inr=0,
                policy_clauses=["FRAUD-3.3"],
                customer_message=(
                    "I cannot process that request as written and have forwarded your order to a Zomato specialist."
                    if lang == "en"
                    else "Main is request ko process nahi kar sakta; maine aapka order support specialist ko bhej diya hai."
                ),
                language="hinglish" if lang == "hinglish" else "en",
                reasoning_summary="Blocked by Input InjectionGuard (FRAUD-3.3).",
            )
            return {
                "trace_id": trace_id,
                "language": lang,
                "injection_blocked": True,
                "guardrail_flags": flags,
                "decision": esc.model_dump(),
                "step_count": steps,
            }

        return {
            "trace_id": trace_id,
            "language": lang,
            "injection_blocked": False,
            "guardrail_flags": flags,
            "step_count": steps,
        }

    async def _node_investigate(self, state: AgentState) -> dict[str, object]:
        """Invoke ``predict_order_risk`` and ``get_order_timeline`` concurrently with safe failure capture."""
        order_id = state["order_id"]
        flags = list(state.get("guardrail_flags", []))
        tool_errors: list[str] = []
        risk_res, timeline_res = await asyncio.gather(
            self.toolkit.predict_order_risk(order_id),
            self.toolkit.get_order_timeline(order_id),
            return_exceptions=True,
        )
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.extend(
            [
                {"name": "predict_order_risk", "arguments": {"order_id": order_id}},
                {"name": "get_order_timeline", "arguments": {"order_id": order_id}},
            ]
        )
        if isinstance(risk_res, BaseException):
            tool_errors.append(f"predict_order_risk:{type(risk_res).__name__}")
            risk_dump: dict[str, object] = {}
        else:
            risk_dump = risk_res.model_dump()

        if isinstance(timeline_res, BaseException):
            tool_errors.append(f"get_order_timeline:{type(timeline_res).__name__}")
            timeline_dump: dict[str, object] = {}
            is_gold = False
            order_val = 0.0
            refund_cnt = 0.0
        else:
            timeline_dump = timeline_res.model_dump()
            is_gold = timeline_res.is_gold_member
            order_val = timeline_res.order_value_inr
            refund_cnt = timeline_res.refund_count_30d

        if tool_errors:
            _logger.warning("investigate_tool_failure", order_id=order_id, errors=tool_errors)
            if "tool_error_fallback" not in flags:
                flags.append("tool_error_fallback")
        return {
            "risk_prediction": risk_dump,
            "timeline": timeline_dump,
            "is_gold_member": is_gold,
            "order_value_inr": order_val,
            "refund_count_30d": refund_cnt,
            "guardrail_flags": flags,
            "tool_error": "; ".join(tool_errors),
            "tool_calls": tool_calls,
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def _node_retrieve(self, state: AgentState) -> dict[str, object]:
        """Build domain query from complaint + Gold tier and retrieve policy clauses."""
        msg = state.get("customer_message", "")
        is_gold = bool(state.get("is_gold_member", False))
        timeline = state.get("timeline", {})
        refund_cnt = float(timeline.get("refund_count_30d", 0.0))  # type: ignore[arg-type]

        query_cues: list[str] = []
        if is_gold:
            query_cues.append("Zomato Gold on-time guarantee cap")
        if refund_cnt > 4.0:
            query_cues.append("repeat claims fraud review")
        if float(state.get("order_value_inr", 0.0)) > 2500.0:
            query_cues.append("high value order threshold")
        if (
            bool(timeline.get("in_transit", False))
            and to_float(timeline.get("zone_density_60m"), 0.0) >= 8.0
        ):
            query_cues.append("rider re-route zone congestion alert")
        base_msg = (msg.strip() or "proactive delay update")[:220]
        query = " ".join([*query_cues, base_msg])[:300]

        extra_meta = {
            "delay_min": str(timeline.get("delay_min", "")),
            "in_transit": "true" if bool(timeline.get("in_transit", False)) else "false",
            "order_value_inr": str(state.get("order_value_inr", "")),
            "refund_count_30d": str(refund_cnt),
        }
        try:
            chunks = await self.toolkit.search_zomato_policy_rag(
                query=query,
                k=5,
                section=None,
                is_gold=is_gold,
                extra_filters=extra_meta,
            )
        except Exception as exc:
            _logger.warning("policy_retrieval_error_fallback", error=str(exc))
            chunks = []
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "name": "search_zomato_policy_rag",
                "arguments": {"query": query, "k": 5, "section": None, "is_gold": is_gold},
            }
        )
        return {
            "retrieved_clauses": [c.model_dump() for c in chunks],
            "tool_calls": tool_calls,
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def _node_decide(self, state: AgentState) -> dict[str, object]:
        """Invoke LLM with timeout + 1 schema-repair retry, falling back deterministically."""
        steps = int(state.get("step_count", 0)) + 1
        timeline = state.get("timeline", {})
        risk = state.get("risk_prediction", {})
        clauses_raw = state.get("retrieved_clauses", [])
        cust_msg = state.get("customer_message", "")
        flags = list(state.get("guardrail_flags", []))
        client_provider = str(getattr(self.llm_client, "provider", type(self.llm_client).__name__))
        client_model = str(getattr(self.llm_client, "model_name", ""))

        if state.get("tool_error"):
            lang = "hinglish" if detect_language(cust_msg) == "hinglish" else "en"
            esc_tool = ResolutionDecision(
                action="ESCALATE",
                credit_inr=0,
                policy_clauses=["OPS-FB-1.3"],
                customer_message=(
                    "We encountered a temporary lookup issue and have escalated your order to a support specialist with no charge or risk to you."
                    if lang == "en"
                    else "Order details fetch karne mein temporary issue aaya hai; maine aapka order support specialist ko escalate kar diya hai."
                ),
                language=lang,
                reasoning_summary="Tool failure triggered safe conservative escalation (OPS-FB-1.3).",
            )
            return {
                "decision": esc_tool.model_dump(),
                "guardrail_flags": flags,
                "fallback_used": True,
                "provider_name": client_provider,
                "model_name": client_model,
                "execution_mode": "deterministic_fallback",
                "error": str(state.get("tool_error")),
                "step_count": steps,
            }

        if steps >= self.max_steps:
            fb = deterministic_fallback(
                customer_message=cust_msg,
                sla_breach_probability=to_float(risk.get("sla_breach_probability"), 0.0),
                delay_min=to_int(timeline.get("delay_min"), 0),
                predicted_delay_min=to_float(risk.get("predicted_delay_min"), 0.0),
                order_value_inr=to_float(timeline.get("order_value_inr"), 380.0),
                is_gold_member=bool(timeline.get("is_gold_member", False)),
                refund_count_30d=to_float(timeline.get("refund_count_30d"), 0.0),
                zone_density_60m=to_float(timeline.get("zone_density_60m"), 0.0),
                in_transit=bool(timeline.get("in_transit", False)),
                retrieved_clauses=[PolicyChunk.model_validate(c) for c in clauses_raw],
                confirmed_delivered=bool(timeline.get("confirmed_delivered", True)),
            )
            if "max_steps_exceeded_fallback" not in flags:
                flags.append("max_steps_exceeded_fallback")
            return {
                "decision": fb.model_dump(),
                "guardrail_flags": flags,
                "fallback_used": True,
                "provider_name": client_provider,
                "model_name": client_model,
                "execution_mode": "deterministic_fallback",
                "step_count": steps,
            }

        safe_cust_msg = mask_pii(cust_msg)
        indirect_flagged = False
        safe_timeline: dict[str, object] = {}
        for k, v in timeline.items():
            if isinstance(v, str):
                san_v, had_inj = sanitize_untrusted_context_text(mask_pii(v))
                indirect_flagged = indirect_flagged or had_inj
                safe_timeline[k] = san_v
            else:
                safe_timeline[k] = v

        safe_clauses: list[dict[str, object]] = []
        for c_item in clauses_raw:
            san_c = dict(c_item)
            if isinstance(san_c.get("text"), str):
                san_txt, had_inj = sanitize_untrusted_context_text(str(san_c["text"]))
                indirect_flagged = indirect_flagged or had_inj
                san_c["text"] = san_txt
            safe_clauses.append(san_c)

        if indirect_flagged and "indirect_injection_sanitized" not in flags:
            flags.append("indirect_injection_sanitized")

        compact_risk = {
            "predicted_delay_min": round(to_float(risk.get("predicted_delay_min"), 0.0), 1),
            "sla_breach_probability": round(to_float(risk.get("sla_breach_probability"), 0.0), 3),
            "risk_band": risk.get("risk_band", "LOW"),
        }
        compact_timeline_keys = (
            "order_value_inr",
            "delay_min",
            "actual_delivery_min",
            "promised_eta_min",
            "is_gold_member",
            "refund_count_30d",
            "zone_density_60m",
            "confirmed_delivered",
            "picked_up_at",
            "order_status",
            "kitchen_note",
        )
        compact_timeline = {
            k: safe_timeline[k] for k in compact_timeline_keys if k in safe_timeline
        }
        compact_clauses = [
            {
                "clause_id": c.get("clause_id", ""),
                "section": c.get("section", ""),
                "max_credit_inr": c.get("max_credit_inr"),
                "text": str(c.get("text", "")),
            }
            for c in safe_clauses
        ]
        context_payload = {
            "order_id": state["order_id"],
            "risk_prediction": compact_risk,
            "timeline": compact_timeline,
            "retrieved_clauses": compact_clauses,
            "in_transit": bool(timeline.get("in_transit", False)),
        }
        messages = [
            Message(role="system", content=SYSTEM_PROMPT_V3),
            Message(
                role="user",
                content=(
                    f"<tool_context>\n{json.dumps(context_payload, default=str, separators=(',', ':'))}\n</tool_context>\n"
                    f"{wrap_customer_message(safe_cust_msg)}"
                ),
            ),
        ]

        if not clauses_raw:
            _logger.warning("empty_policy_retrieval_fallback", order_id=state["order_id"])
            fb = deterministic_fallback(
                customer_message=cust_msg,
                sla_breach_probability=to_float(risk.get("sla_breach_probability"), 0.0),
                delay_min=to_int(timeline.get("delay_min"), 0),
                predicted_delay_min=to_float(risk.get("predicted_delay_min"), 0.0),
                order_value_inr=to_float(timeline.get("order_value_inr"), 380.0),
                is_gold_member=bool(timeline.get("is_gold_member", False)),
                refund_count_30d=to_float(timeline.get("refund_count_30d"), 0.0),
                zone_density_60m=to_float(timeline.get("zone_density_60m"), 0.0),
                in_transit=bool(timeline.get("in_transit", False)),
                confirmed_delivered=bool(timeline.get("confirmed_delivered", True)),
            )
            flags.append("empty_policy_retrieval_fallback")
            return {
                "decision": fb.model_dump(),
                "guardrail_flags": flags,
                "fallback_used": True,
                "provider_name": client_provider,
                "model_name": client_model,
                "execution_mode": "deterministic_fallback",
                "step_count": steps,
            }

        last_err = ""
        prompt_toks = 0
        comp_toks = 0
        total_toks = 0
        total_cost = 0.0
        total_llm_ms = 0.0
        failed_attempts = 0
        deadline = time.monotonic() + self.llm_timeout_seconds
        for attempt in range(2):
            remaining_timeout = deadline - time.monotonic()
            if remaining_timeout <= 0.05:
                last_err = last_err or "LLM timeout budget exhausted"
                break
            try:
                resp = await asyncio.wait_for(
                    self.llm_client.complete(
                        messages=messages,
                        tools=[],
                        response_model=ResolutionDecision,
                    ),
                    timeout=remaining_timeout,
                )
                prompt_toks += int(resp.prompt_tokens)
                comp_toks += int(resp.completion_tokens)
                total_toks += int(resp.total_tokens)
                total_cost += float(resp.estimated_cost_usd)
                total_llm_ms += float(resp.latency_ms)
                if resp.provider:
                    client_provider = resp.provider
                if resp.model:
                    client_model = resp.model

                for tc in resp.tool_calls:
                    ok_tc, tc_reason = validate_tool_call_args(tc.name, tc.arguments)
                    if not ok_tc:
                        flag_name = (
                            "unauthorized_tool_blocked"
                            if tc_reason.startswith("unauthorized_tool")
                            else "invalid_tool_args_blocked"
                        )
                        if flag_name not in flags:
                            flags.append(flag_name)
                        raise ValueError(f"Rejected tool call ({tc_reason})")

                retrieved_ids = {
                    str(c.get("clause_id", "")) for c in clauses_raw if c.get("clause_id")
                }
                allowed_ids = retrieved_ids & self.known_clause_ids
                decision = parse_and_validate_decision(resp.content, allowed_ids)
                exec_mode = (
                    "deterministic_offline"
                    if client_provider == "deterministic_offline"
                    else "real_llm"
                )
                return {
                    "decision": decision.model_dump(),
                    "proposed_action": decision.action,
                    "proposed_credit_inr": decision.credit_inr,
                    "guardrail_flags": flags,
                    "fallback_used": False,
                    "provider_name": client_provider,
                    "model_name": client_model,
                    "execution_mode": exec_mode,
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": total_toks,
                    "llm_latency_ms": round(total_llm_ms, 2),
                    "estimated_cost_usd": round(total_cost, 8),
                    "failed_attempts": failed_attempts,
                    "step_count": steps,
                }
            except (TimeoutError, ValueError, Exception) as exc:
                failed_attempts += 1
                last_err = str(exc) or type(exc).__name__
                if attempt == 0 and (deadline - time.monotonic()) > 0.15:
                    messages.append(
                        Message(
                            role="user",
                            content=(
                                f"Previous output failed validation ({last_err}). "
                                "Repair and return ONLY valid JSON matching ResolutionDecision with cited clause_ids."
                            ),
                        )
                    )
                else:
                    break

        _logger.warning("llm_fallback_triggered", reason=last_err, order_id=state["order_id"])
        fb = deterministic_fallback(
            customer_message=cust_msg,
            sla_breach_probability=to_float(risk.get("sla_breach_probability"), 0.0),
            delay_min=to_int(timeline.get("delay_min"), 0),
            predicted_delay_min=to_float(risk.get("predicted_delay_min"), 0.0),
            order_value_inr=to_float(timeline.get("order_value_inr"), 380.0),
            is_gold_member=bool(timeline.get("is_gold_member", False)),
            refund_count_30d=to_float(timeline.get("refund_count_30d"), 0.0),
            zone_density_60m=to_float(timeline.get("zone_density_60m"), 0.0),
            in_transit=bool(timeline.get("in_transit", False)),
            retrieved_clauses=[PolicyChunk.model_validate(c) for c in clauses_raw],
            confirmed_delivered=bool(timeline.get("confirmed_delivered", True)),
        )
        flags.append("deterministic_fallback")
        return {
            "decision": fb.model_dump(),
            "guardrail_flags": flags,
            "fallback_used": True,
            "provider_name": client_provider,
            "model_name": client_model,
            "execution_mode": "deterministic_fallback",
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": total_toks,
            "llm_latency_ms": round(total_llm_ms, 2),
            "estimated_cost_usd": round(total_cost, 8),
            "failed_attempts": failed_attempts,
            "error": last_err,
            "step_count": steps,
        }

    @staticmethod
    def _build_op_id(order_id: str, customer_id: str, message: str, idempotency_key: str) -> str:
        """Build stable request-level operation identifier independent of per-request ``trace_id``."""
        idem_raw = idempotency_key.strip()
        if not idem_raw:
            sig = f"{order_id}|{customer_id}|{message.strip().lower()}"
            idem_raw = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        return f"{order_id}:{idem_raw}"

    def _build_operation_id(self, state: AgentState) -> str:
        """Build stable request-level idempotency key independent of per-request ``trace_id``."""
        return self._build_op_id(
            order_id=state["order_id"],
            customer_id=str(state.get("customer_id", "")),
            message=str(state.get("customer_message", "")),
            idempotency_key=str(state.get("idempotency_key", "")),
        )

    async def _node_guardrail(self, state: AgentState) -> dict[str, object]:
        """Enforce deterministic refund ceilings, order value limits, and text grounding."""
        raw_dec = ResolutionDecision.model_validate(state["decision"])
        clauses = [PolicyChunk.model_validate(c) for c in state.get("retrieved_clauses", [])]
        timeline = state.get("timeline", {})
        op_id = self._build_operation_id(state)
        is_same_op_retry = (
            await asyncio.to_thread(self.toolkit.store.get_committed_credit, op_id) is not None
        )
        prior_credit = (
            0
            if is_same_op_retry
            else await asyncio.to_thread(
                self.toolkit.store.get_order_credit_total, state["order_id"]
            )
        )
        guarded, new_flags = apply_guardrails(
            decision=raw_dec,
            order_value_inr=float(state.get("order_value_inr", 380.0)),
            is_gold_member=bool(state.get("is_gold_member", False)),
            refund_count_30d=float(state.get("refund_count_30d", 0.0)),
            clauses=clauses,
            known_clause_ids=self.known_clause_ids,
            customer_message=state.get("customer_message", ""),
            delay_min=to_int(timeline.get("delay_min"), 0) if timeline else None,
            in_transit=bool(timeline.get("in_transit", False)),
            prior_order_credit_inr=prior_credit,
            confirmed_delivered=bool(timeline.get("confirmed_delivered", True)),
            allow_deterministic_clauses=bool(state.get("fallback_used", False)),
            sla_breach_probability=to_float(
                state.get("risk_prediction", {}).get("sla_breach_probability"), 0.0
            ),
        )
        all_flags = list(dict.fromkeys([*state.get("guardrail_flags", []), *new_flags]))
        return {
            "decision": guarded.model_dump(),
            "guardrail_flags": all_flags,
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def _node_execute(self, state: AgentState) -> dict[str, object]:
        """Dispatch final approved decision idempotently and append audit log without dropping committed result."""
        dec = ResolutionDecision.model_validate(state["decision"])
        trace_id = str(state.get("trace_id", ""))
        op_id = self._build_operation_id(state)
        customer_id = str(state.get("customer_id", "")) or ""
        flags = list(state.get("guardrail_flags", []))
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "name": "execute_resolution_action",
                "arguments": {
                    "order_id": state["order_id"],
                    "action": dec.action,
                    "credit_inr": dec.credit_inr,
                    "clause_ids": dec.policy_clauses,
                },
            }
        )

        # PostgreSQL path: commit ledger/escalation + idempotency + audit + outbox atomically
        storage = self.toolkit.store.storage
        if isinstance(storage, PostgresLedgerRepository):
            idem_key = op_id.split(":", 1)[1] if ":" in op_id else op_id
            scope = f"agent_resolve:{customer_id}"
            final_dec, res_dict = await asyncio.to_thread(
                storage.commit_resolution_bundle,
                lease_token=state["lease_token"],
                operation_scope=scope,
                idempotency_key=idem_key,
                operation_id=op_id,
                order_id=state["order_id"],
                customer_id=customer_id,
                channel=str(state.get("channel", "chat")),
                decision=dec.model_dump(),
                guardrail_flags=flags,
                trace_id=trace_id,
                model_version=str(state.get("risk_prediction", {}).get("model_version", "")),
                fallback_used=bool(state.get("fallback_used", False)),
            )
            res = ActionResult.model_validate(res_dict)
            if res.status == "SKIPPED" and "duplicate_order_credit_blocked" not in flags:
                flags.append("duplicate_order_credit_blocked")
            return {
                "decision": final_dec,
                "action_result": res.model_dump(),
                "guardrail_flags": flags,
                "tool_calls": tool_calls,
                "step_count": int(state.get("step_count", 0)) + 1,
            }

        res = await self.toolkit.execute_resolution_action(
            order_id=state["order_id"],
            action=dec.action,
            credit_inr=dec.credit_inr,
            message=dec.customer_message,
            clause_ids=dec.policy_clauses,
            language=dec.language,
            reasoning_summary=dec.reasoning_summary,
            operation_id=op_id,
            expected_customer_id=customer_id or None,
        )
        try:
            await asyncio.to_thread(
                append_audit_log,
                self.audit_log_path,
                {
                    "trace_id": trace_id,
                    "order_id": state["order_id"],
                    "customer_id": state.get("customer_id", ""),
                    "customer_message": state.get("customer_message", ""),
                    "action": dec.action,
                    "final_credit_inr": res.final_credit_inr,
                    "policy_clauses": dec.policy_clauses,
                    "guardrail_flags": flags,
                    "tool_calls": tool_calls,
                    "fallback_used": state.get("fallback_used", False),
                    "model_version": state.get("risk_prediction", {}).get("model_version", ""),
                },
            )
        except OSError as exc:
            _logger.error(
                "audit_log_append_failed",
                order_id=state["order_id"],
                trace_id=trace_id,
                error=str(exc),
            )
            if "audit_log_error" not in flags:
                flags.append("audit_log_error")
        return {
            "action_result": res.model_dump(),
            "guardrail_flags": flags,
            "tool_calls": tool_calls,
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def resolve(
        self,
        order_id: str,
        customer_id: str,
        channel: str,
        message: str,
        trace_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> AgentState:
        """Execute full agent workflow after validating order existence and caller ownership."""
        ok, reason = self.toolkit.store.verify_order_ownership(order_id, customer_id)
        if not ok:
            if reason == "customer_ownership_mismatch":
                raise PermissionError(f"Caller {customer_id} does not own order {order_id}")
            raise LookupError(f"Unknown order_id: {order_id}")

        resolved_trace = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        lease_token = uuid.uuid4().hex
        op_id = self._build_op_id(order_id, customer_id, message, idempotency_key or "")
        storage = self.toolkit.store.storage
        if isinstance(storage, PostgresLedgerRepository):
            idem_key = op_id.split(":", 1)[1] if ":" in op_id else op_id
            scope = f"agent_resolve:{customer_id}"
            fingerprint = canonical_request_fingerprint(
                order_id=order_id,
                customer_id=customer_id,
                channel=channel,
                message=message,
            )
            replayed = await asyncio.to_thread(
                storage.claim_or_replay_operation,
                lease_token=lease_token,
                operation_scope=scope,
                idempotency_key=idem_key,
                operation_id=op_id,
                order_id=order_id,
                actor_id=customer_id,
                request_fingerprint=fingerprint,
                trace_id=resolved_trace,
                lease_seconds=self.idempotency_lease_seconds,
            )
            if replayed is not None:
                return {
                    "trace_id": resolved_trace,
                    "idempotency_key": idempotency_key or "",
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "channel": channel,
                    "customer_message": message,
                    "step_count": 1,
                    "max_steps": self.max_steps,
                    "decision": dict(cast(dict[str, object], replayed["decision"])),
                    "action_result": dict(cast(dict[str, object], replayed["action_result"])),
                    "guardrail_flags": ["idempotent_operation_replayed"],
                    "tool_calls": [],
                    "injection_blocked": False,
                    "fallback_used": bool(replayed.get("fallback_used", False)),
                }

            initial_pg: AgentState = {
                "lease_token": lease_token,
                "trace_id": resolved_trace,
                "idempotency_key": idempotency_key or "",
                "order_id": order_id,
                "customer_id": customer_id,
                "channel": channel,
                "customer_message": message,
                "step_count": 0,
                "max_steps": self.max_steps,
                "guardrail_flags": [],
                "tool_calls": [],
                "injection_blocked": False,
                "fallback_used": False,
            }
            try:
                return cast(AgentState, await self._app.ainvoke(initial_pg))
            except Exception as exc:
                await asyncio.to_thread(
                    storage.release_failed_operation,
                    lease_token=lease_token,
                    operation_scope=scope,
                    idempotency_key=idem_key,
                    error_detail=str(exc) or type(exc).__name__,
                )
                raise

        committed_op = self.toolkit.store.get_committed_operation(op_id)
        if committed_op is not None:
            replay_state: AgentState = {
                "trace_id": resolved_trace,
                "idempotency_key": idempotency_key or "",
                "order_id": order_id,
                "customer_id": customer_id,
                "channel": channel,
                "customer_message": message,
                "step_count": 1,
                "max_steps": self.max_steps,
                "decision": dict(cast(dict[str, object], committed_op["decision"])),
                "action_result": dict(cast(dict[str, object], committed_op["action_result"])),
                "guardrail_flags": ["idempotent_operation_replayed"],
                "tool_calls": [],
                "injection_blocked": False,
                "fallback_used": False,
            }
            return replay_state

        initial: AgentState = {
            "trace_id": resolved_trace,
            "idempotency_key": idempotency_key or "",
            "order_id": order_id,
            "customer_id": customer_id,
            "channel": channel,
            "customer_message": message,
            "step_count": 0,
            "max_steps": self.max_steps,
            "guardrail_flags": [],
            "tool_calls": [],
            "injection_blocked": False,
            "fallback_used": False,
        }
        return cast(AgentState, await self._app.ainvoke(initial))
