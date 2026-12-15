# SOP 01 — General Delay Compensation (`delay`)
section: delay

## CX-DEL-1.1 Proactive delay notification
If a live order has a calibrated SLA breach probability >= 0.60 or predicted delay > 10 minutes while still in transit, the system must proactively notify the customer with the updated ETA before they contact support. Proactive updates do not issue monetary credit unless the order is already delayed beyond compensation thresholds.

## CX-DEL-1.2 Severe traffic and monsoon grace window
During Stormy weather or Jam traffic density across a delivery zone, expected delivery times carry a +10 minute operational buffer before proactive delay compensation applies; however, honest ETA communication must still be sent immediately.

## CX-REF-2.3 Delay compensation
If an order is delivered more than 15 minutes after the promised ETA due to reasons not caused by the customer, the customer is eligible for a Zomato credit of up to 20% of the order value, capped at ₹150 per order.
max_credit_inr: 150

## CX-DEL-1.4 Rider re-route and zone congestion alert
When predicted delay exceeds 12 minutes and trailing 60-minute zone order density is congested, the agent should emit a REROUTE_ALERT for operations dispatch while keeping the customer informed with a polite ETA update.
