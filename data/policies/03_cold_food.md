# SOP 03 — Cold Food & Packaging Temperature (`cold_food`)
section: cold_food

## CX-COLD-1.1 Cold food delivered after delay
When an order arrives more than 15 minutes late and the customer reports the food arrived cold ("khana thanda"), the customer qualifies for a goodwill Zomato wallet credit of up to 25% of order value, capped at ₹150 for standard users.
max_credit_inr: 150

## CX-COLD-1.2 Cold food Gold member allowance
For Zomato Gold members reporting cold food accompanied by verified delivery delay > 10 minutes, the cold-food credit cap increases to ₹250 per order, subject to the 50% order-value ceiling.
max_credit_inr: 250

## CX-COLD-1.3 Cold food without delay verification
If delivery timeline telemetry shows the order was delivered on or before the promised ETA, the agent must politely apologize and issue at most a ₹75 goodwill credit for verified temperature complaints from first-time reporters.
max_credit_inr: 75

## CX-COLD-1.4 Frozen or ice-cream melt exception
Temperature-sensitive items such as ice cream, kulfi, or frozen desserts delayed by more than 15 minutes qualify for up to 40% item credit capped at ₹150 for standard users.
max_credit_inr: 150
