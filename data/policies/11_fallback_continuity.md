# SOP 11 — Deterministic Fallback & Outage Continuity (`escalation`)
section: escalation

## OPS-FB-1.1 LLM timeout or invalid output fallback
If the LLM provider exceeds the 2.5 second latency timeout, returns an error, or fails schema validation twice, the system must invoke the deterministic fallback rule table without dropping the customer request.

## OPS-FB-1.2 Deterministic fallback credit eligibility
Under fallback mode, if calibrated sla_breach_probability >= 0.60 and verified delay > 15 minutes (or > 10 minutes for Zomato Gold per GOLD-1.3), and refund_count_30d <= 4 and order_value_inr <= ₹2,500, issue a template apology and a capped Zomato credit within standard CX-REF-2.3 (₹150) or Gold GOLD-1.4 (₹250) limits.
max_credit_inr: 150

## OPS-FB-1.3 Deterministic fallback mandatory escalation
Under fallback mode, if risk signals are ambiguous, delay <= 15 minutes with dispute intent, or any fraud/high-value rule triggers, route directly to ESCALATE with a polite acknowledgement message.
