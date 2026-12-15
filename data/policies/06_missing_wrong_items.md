# SOP 06 — Missing Items & Wrong Order (`refund`)
section: refund

## CX-MIS-3.1 Single side item or add-on missing
When a single low-value item, beverage, or accompaniment is reported missing on a normal-value order, the agent may issue a partial Zomato credit up to ₹150 (capped at 50% of order value) after verifying restaurant prep logs.
max_credit_inr: 150

## CX-MIS-3.2 Gold missing item courtesy cap
Zomato Gold members reporting a missing main or side item receive streamlined resolution up to ₹250 (capped at 50% of order value) when order_value_inr <= ₹2,500.
max_credit_inr: 250

## CX-MIS-3.3 Entire wrong order delivered
When the customer reports receiving a completely wrong order belonging to another customer, escalate to a human agent if replacement or full refund above ₹250 is required.

## CX-MIS-3.4 Repeated missing-item complaints on same restaurant
If restaurant kitchen_note indicates "bulk order ahead" or high prep congestion during missing item claims, record the restaurant flag and issue capped item credit without blaming the rider.
max_credit_inr: 150
