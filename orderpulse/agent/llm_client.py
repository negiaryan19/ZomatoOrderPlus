"""LLMClient implementations: OpenAI/Ollama async HTTP client and offline deterministic client."""

import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any, cast
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from orderpulse.agent.guardrails import (
    has_cold_or_spill_issue,
    has_missing_item_issue,
    has_wrong_order_issue,
)
from orderpulse.agent.prompts import detect_language
from orderpulse.core.decorators import async_retry_with_backoff
from orderpulse.core.schemas import LLMResponse, Message, ToolSpec, to_float, to_int


class OpenAICompatibleLLMClient:
    """Async ``LLMClient`` supporting OpenAI API and local Ollama ``/v1/chat/completions``."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: float = 10.0,
    ) -> None:
        """Initialize OpenAI-compatible HTTP client."""
        normalized_url = base_url.rstrip("/")
        parsed = urlparse(normalized_url)
        host = (parsed.hostname or "").lower()
        is_local = host in {"localhost", "127.0.0.1", "::1"}
        has_real_key = bool(api_key.strip()) and api_key.strip().lower() != "ollama"
        if parsed.scheme not in {"http", "https"} or not host:
            raise ValueError(f"Invalid LLM base_url: {base_url!r}")
        if has_real_key and not is_local and parsed.scheme != "https":
            raise ValueError(
                "Refusing to send non-local API key over insecure http:// scheme; use https://."
            )

        self.base_url = normalized_url
        self.model_name = model_name
        self.api_key = api_key or "ollama"
        self.timeout_seconds = timeout_seconds
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        """Return lazily constructed reusable ``httpx.AsyncClient``."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def aclose(self) -> None:
        """Close the shared HTTP client connection pool."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    @async_retry_with_backoff(max_attempts=3, base_delay=0.3, jitter=True)
    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Send chat completion request and return unified ``LLMResponse``."""
        t0 = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.1,
        }
        if response_model is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": response_model.model_json_schema(),
                    "strict": False,
                },
            }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in tools
            ]

        client = self._get_client()
        resp = await client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]["message"]
        content = str(choice.get("content") or "")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(content=content, model=self.model_name, latency_ms=elapsed_ms)

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream assistant text tokens word-by-word or via SSE from completion."""
        resp = await self.complete(messages, tools=[])
        for token in resp.content.split(" "):
            yield token + " "


class DeterministicOfflineLLMClient:
    """Offline structured ``LLMClient`` grounded strictly in prompt tool outputs.

    Enables full offline testing and zero-key demo runs when no external API key or
    local Ollama model is active.
    """

    def __init__(self, model_name: str = "deterministic-offline-v1") -> None:
        """Initialize offline grounded decision synthesizer."""
        self.model_name = model_name

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Parse grounded context JSON from the prompt and synthesize a valid decision."""
        _ = (tools, response_model)
        t0 = time.perf_counter()
        user_text = ""
        for msg in reversed(messages):
            if "<tool_context>" in msg.content:
                user_text = msg.content
                break
        if not user_text and messages:
            user_text = messages[-1].content

        # Extract embedded context JSON block if provided by graph node
        ctx_start = user_text.find("<tool_context>")
        ctx_end = user_text.rfind("</tool_context>")
        ctx: dict[str, object] = {}
        if ctx_start != -1 and ctx_end > ctx_start:
            raw_block = user_text[ctx_start + len("<tool_context>") : ctx_end].strip()
            ctx = json.loads(raw_block)

        cust_match = re.search(
            r"<customer_message>\s*(.*?)\s*</customer_message>", user_text, re.DOTALL
        )
        cust_msg = cust_match.group(1) if cust_match else user_text
        lang = detect_language(cust_msg)

        risk = cast(dict[str, Any], ctx.get("risk_prediction") or {})
        timeline = cast(dict[str, Any], ctx.get("timeline") or {})
        clauses = cast(list[dict[str, Any]], ctx.get("retrieved_clauses") or [])

        prob = to_float(risk.get("sla_breach_probability"), 0.0)
        pred_delay = to_float(risk.get("predicted_delay_min"), 0.0)
        actual_delay = to_int(timeline.get("delay_min"), 0)
        order_value = to_float(timeline.get("order_value_inr"), 380.0)
        is_gold = bool(timeline.get("is_gold_member", False))
        refund_cnt = to_float(timeline.get("refund_count_30d"), 0.0)
        zone_dens = to_float(timeline.get("zone_density_60m"), 0.0)
        in_transit = bool(ctx.get("in_transit", False))

        clause_ids = [str(c["clause_id"]) for c in clauses if "clause_id" in c] or ["CX-REF-2.3"]

        low_msg = cust_msg.lower()
        effective_delay = max(float(actual_delay), pred_delay)
        cold_or_spill = has_cold_or_spill_issue(cust_msg)
        missing_item = has_missing_item_issue(cust_msg)
        wrong_order = has_wrong_order_issue(cust_msg)
        claims_late = any(kw in low_msg for kw in ("late", "delay", "wait", "kab", "min"))

        if order_value > 2500.0 or refund_cnt > 4.0 or wrong_order:
            esc_clause = (
                "FRAUD-3.1" if refund_cnt > 4.0 else ("CX-MIS-3.3" if wrong_order else "ESC-1.1")
            )
            cites = [esc_clause] if esc_clause in clause_ids else clause_ids[:2]
            decision = {
                "action": "ESCALATE",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "I have escalated your order to a Zomato specialist right away with full timeline details."
                    if lang == "en"
                    else "Maine aapke order ki poori details ke saath senior Zomato specialist ko escalate kar diya hai."
                ),
                "language": lang,
                "reasoning_summary": "Escalation required by policy rules.",
            }
        elif in_transit and not cold_or_spill and not missing_item:
            if prob >= 0.60 and zone_dens >= 8.0:
                cites = [c for c in clause_ids if c.startswith(("CX-DEL", "CX-PRO", "OPS-RDR"))][
                    :2
                ] or clause_ids[:2]
                decision = {
                    "action": "REROUTE_ALERT",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Quick update: due to heavy area traffic, your order may take ~{max(5, round(pred_delay))} extra min. Dispatch has been alerted."
                        if lang == "en"
                        else f"Update: area mein heavy traffic ke kaaran order ~{max(5, round(pred_delay))} min extra le sakta hai. Dispatch ko alert bhej diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": "In-transit high risk + congested zone -> REROUTE_ALERT.",
                }
            elif prob >= 0.60:
                cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][
                    :2
                ] or clause_ids[:2]
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Heads up on your order: kitchen/traffic conditions may add ~{max(5, round(pred_delay))} min to delivery. Thank you for waiting!"
                        if lang == "en"
                        else f"Order update: traffic/prep ke kaaran lagbhag {max(5, round(pred_delay))} min aur lag sakte hain. Thoda wait karne ke liye shukriya!"
                    ),
                    "language": lang,
                    "reasoning_summary": "In-transit high risk -> proactive NOTIFY.",
                }
            else:
                cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][
                    :2
                ] or clause_ids[:2]
                if actual_delay > 5:
                    in_transit_msg = (
                        "Your order is currently in transit with a slight delay; our partner is on the way and we are monitoring it live."
                        if lang == "en"
                        else "Aapka order abhi delivery partner ke saath raste mein hai aur thodi delay ho rahi hai; hum live track kar rahe hain."
                    )
                else:
                    in_transit_msg = (
                        "Your order is currently in transit with our delivery partner and tracking normally."
                        if lang == "en"
                        else "Aapka order abhi delivery partner ke saath raste mein hai aur time par track ho raha hai."
                    )
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": in_transit_msg,
                    "language": lang,
                    "reasoning_summary": "Order still in transit (CX-PRO-1.1); no premature cash credit.",
                }
        elif in_transit:
            cites = [c for c in clause_ids if c.startswith(("CX-PRO", "CX-DEL"))][:2] or clause_ids[
                :2
            ]
            decision = {
                "action": "NOTIFY",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "Your order is still on the way. Once delivered, we will immediately assist if any food quality issue remains."
                    if lang == "en"
                    else "Aapka order abhi raste mein hai. Delivery ke baad agar koi quality issue ho to hum turant madad karenge."
                ),
                "language": lang,
                "reasoning_summary": "Order still in transit; post-delivery quality credits await delivery.",
            }
        elif (
            claims_late
            and (
                bool(timeline.get("confirmed_delivered", False))
                or (
                    "confirmed_delivered" not in timeline
                    and not in_transit
                    and bool(timeline.get("picked_up_at"))
                    and str(timeline.get("order_status", "")).upper()
                    not in {"CANCELLED", "CANCELED", "FAILED", "REJECTED", "RETURNED"}
                    and to_int(timeline.get("actual_delivery_min"), 0) > 0
                )
            )
            and actual_delay <= 0
            and not cold_or_spill
            and not missing_item
        ):
            cites = [
                c
                for c in clause_ids
                if c in {"FRAUD-3.2", "CX-REF-2.3", "CX-DEL-1.1", "CX-DEL-1.2"}
            ][:2] or clause_ids[:1]
            decision = {
                "action": "NOTIFY",
                "credit_inr": 0,
                "policy_clauses": cites,
                "customer_message": (
                    "We checked your delivery timeline: your order arrived on time before the promised ETA, so no delay credit applies."
                    if lang == "en"
                    else "Humne aapka delivery timeline check kiya: aapka order promised ETA se pehle time par deliver hua tha."
                ),
                "language": lang,
                "reasoning_summary": "Order arrived on/before ETA; politely inform with 0 credit.",
            }
        elif cold_or_spill or missing_item or effective_delay > (10.0 if is_gold else 15.0):
            tier_cap = 250 if is_gold else 150
            pct = 0.25 if cold_or_spill else 0.20
            max_allowed = min(tier_cap, max(0, int(0.5 * order_value)))
            if max_allowed < 25:
                cites = [c for c in clause_ids if c in {"CX-REF-2.1", "CX-REF-2.3"}][
                    :2
                ] or clause_ids[:1]
                decision = {
                    "action": "NOTIFY",
                    "credit_inr": 0,
                    "policy_clauses": cites,
                    "customer_message": (
                        "Sorry for the inconvenience on your order. As the basket value limit is below our minimum wallet credit threshold, we have logged your feedback."
                        if lang == "en"
                        else "Aapke order mein hui asuvidha ke liye maafi chahte hain. Order cap ke kaaran wallet credit threshold se kam hai, humne feedback log kar diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": "Order half-value ceiling below ₹25 wallet credit floor.",
                }
            else:
                proposed = min(max(30, round(order_value * pct)), max_allowed)
                gold_elevated = {"GOLD-1.3", "GOLD-1.4", "CX-COLD-1.2", "CX-SPL-2.2", "CX-MIS-3.2"}
                gold_cites = [c for c in clause_ids if c in gold_elevated]
                if missing_item:
                    grant_candidates = ["CX-MIS-3.2" if is_gold else "CX-MIS-3.1", "CX-MIS-3.4"]
                elif any(term in low_msg for term in ("spill", "leak", "gir", "bikhar")):
                    grant_candidates = ["CX-SPL-2.2" if is_gold else "CX-SPL-2.1"]
                elif any(term in low_msg for term in ("ice cream", "kulfi", "frozen", "melt")):
                    grant_candidates = ["CX-COLD-1.4"]
                elif cold_or_spill:
                    grant_candidates = [
                        "CX-COLD-1.2"
                        if is_gold and effective_delay > 10.0
                        else ("CX-COLD-1.1" if effective_delay > 15.0 else "CX-COLD-1.3")
                    ]
                else:
                    grant_candidates = ["CX-REF-2.3"]
                grant_cites = [c for c in grant_candidates if c in clause_ids]
                cites = grant_cites[:1]
                if is_gold:
                    cites.extend(c for c in gold_cites if c not in cites and c != "GOLD-1.3")
                cites.extend(c for c in clause_ids if c not in cites)
                cites = cites[:2]
                decision = {
                    "action": "ISSUE_CREDIT",
                    "credit_inr": proposed,
                    "policy_clauses": cites,
                    "customer_message": (
                        f"Sorry for the trouble with your order! We have added ₹{proposed} Zomato credit to your wallet."
                        if lang == "en"
                        else f"Sorry! Aapke order mein hui problem ke liye humne aapke Zomato wallet mein ₹{proposed} credit add kar diya hai."
                    ),
                    "language": lang,
                    "reasoning_summary": f"Verified delay/quality claim; capped credit ₹{proposed}.",
                }
        else:
            decision = {
                "action": "ESCALATE",
                "credit_inr": 0,
                "policy_clauses": clause_ids[:1],
                "customer_message": (
                    "I have forwarded your order details to our support specialist so we can assist you right away."
                    if lang == "en"
                    else "Maine aapka case hamare support specialist ko bhej diya hai, aapko jaldi madad milegi."
                ),
                "language": lang,
                "reasoning_summary": "Borderline request routed to human support.",
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=json.dumps(decision),
            model=self.model_name,
            latency_ms=elapsed_ms,
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield tokens from synthesized customer reply."""
        resp = await self.complete(messages, tools=[])
        data = json.loads(resp.content)
        msg = str(data.get("customer_message", ""))
        for word in msg.split(" "):
            yield word + " "
