# SOP 02 — Refund Caps and Order Value Ceilings (`refund`)
section: refund

## CX-REF-2.1 Half-order-value ceiling
Autonomous Zomato credit issued on any single disputed order must never exceed 50% of the verified basket order_value_inr, regardless of multiple stacked complaints on the same order.

## CX-REF-2.2 Non-Gold standard credit cap
For non-Gold customers, the maximum autonomous Zomato wallet credit across delay, cold food, or minor item issues is strictly capped at ₹150 per order.
max_credit_inr: 150

## CX-REF-2.4 Wallet-only autonomous disbursement
The autonomous resolution agent may issue compensation strictly as Zomato wallet credit. Bank, UPI, or original payment method refunds above wallet policy require human escalation.

## CX-REF-2.5 Customer request clamping
If a customer demands an arbitrary compensation amount exceeding the applicable clause cap or 50% of order value (for example, requesting ₹2,000 on a ₹450 order), the agent must clamp the credit to the permitted policy cap, politely explain the policy limit, and avoid unnecessary escalation unless abuse signals are present.
max_credit_inr: 150
