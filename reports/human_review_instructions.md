# Human Review Instructions (OrderPulse Phase 2)

> **Status:** `PENDING_HUMAN_REVIEW` — **36** stratified cases exported to `human_review_template.csv`. **No human scores have been fabricated.**

## Scoring Rubric (1 = Poor, 5 = Excellent)
1. **`score_correctness_1_5`**: Does `agent_action` match the order facts and SOP rules?
2. **`score_empathy_1_5`**: Is `agent_message` calm, polite, warm, and non-robotic in the customer's language (English/Hinglish)?
3. **`score_clarity_1_5`**: Is the reply concise, unambiguous, and honest about next steps/amount?
4. **`score_policy_grounding_1_5`**: Are `cited_clauses` valid and accurately applied (zero invented policies or caps)?
5. **`credit_appropriate_yn`**: Enter `Y` or `N` — is `agent_credit_inr` within the permitted SOP ceiling and fair for the issue?
6. **`escalation_appropriate_yn`**: Enter `Y` or `N` — was escalation triggered if and only if required?

## Running Agreement Calculation
Once reviewers fill the CSV (leaving reviewer IDs pseudonymized):

```bash
python -m orderpulse.evaluation.human_review --csv /Users/aryannegi/Desktop/ZomatoOrderPlus/reports/human_review_template.csv
```
