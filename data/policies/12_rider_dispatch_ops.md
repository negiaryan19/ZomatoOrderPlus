# SOP 12 — Rider Re-Route & Operations Dispatch (`delay`)
section: delay

## OPS-RDR-1.1 Zone overload re-balance alert
When trailing 60-minute zone order density exceeds peak threshold and predicted delay is > 12 minutes for a still-preparing order, emit REROUTE_ALERT so the Zone Ops Manager can reassign or rebalance nearby riders.

## OPS-RDR-1.2 Batched delivery transparency
For batched trips (multiple_deliveries >= 2), inform the customer proactively if their order is second or third in the drop sequence without exposing other customers' locations or personal details.

## OPS-RDR-1.3 Monsoon and waterlogging safety priority
In Stormy weather or heavy waterlogging alerts, never incentivize unsafe rider speeding; communicate revised safe ETAs and apply CX-REF-2.3 / GOLD-1.4 delay compensation cleanly once breach thresholds are met.
max_credit_inr: 150
