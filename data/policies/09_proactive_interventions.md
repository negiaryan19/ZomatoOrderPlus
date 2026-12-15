# SOP 09 — Proactive In-Transit Delay Interventions (`delay`)
section: delay

## CX-PRO-1.1 High-risk live order notification
When an active in-transit order has calibrated sla_breach_probability >= 0.60 and the customer has not yet complained, trigger NOTIFY with the predicted delay window and empathetic reassurance; do not issue credit prematurely unless an active Gold or storm guarantee clause applies.

## CX-PRO-1.2 Kitchen bottleneck detection
When prep_logs kitchen_note mentions bottlenecks such as "gas khatam", "bulk order ahead", or "10 min extra" alongside high trailing 30-minute kitchen load, incorporate kitchen delay into the proactive customer ETA update.

## CX-PRO-1.3 Festival and IPL match peak protocol
During festival nights (is_festival = True) or IPL match windows (19:30 to 23:30), proactive ETA updates must explicitly mention high peak-hour demand and avoid over-promising exact recovery minutes.

## CX-PRO-1.4 Rider GPS gap handling
If rider_pings has a telemetry gap of 3 to 8 minutes in a low-network zone, avoid assuming cancellation; rely on OrderPulseNet calibrated risk and last known speed before triggering a rider alert.
