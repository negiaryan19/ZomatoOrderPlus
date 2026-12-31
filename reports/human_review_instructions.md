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
Prefer the dashboard's **Human Review Workspace**: enter a pseudonymous reviewer ID,
read the case and relevant policies, complete all four scores and both judgments,
then select **Save and next**. Scores are saved separately in
`reports/human_review_responses.csv`; the reference template stays unchanged.
Complete all 36 cases to reach `COMPLETED` (30 satisfies the minimum review count,
but the workspace correctly remains `IN_PROGRESS` until all cases are scored).

From the repository root, calculate agreement using both files:

```bash
python -m orderpulse.evaluation.human_review \
  --csv reports/human_review_template.csv \
  --responses reports/human_review_responses.csv
```

Do not regenerate the template during a review round. Saved responses must match
the exact cases, order facts, and agent outputs in that template. If the dashboard
reports a context mismatch, archive the old template and responses together, then
start a separate review round. Do not rename review IDs or copy scores to bypass
the check. Export the responses CSV and keep it with its matching template.

For a blind review, avoid revealing automated scores until after submitting your
judgment. The repository's current template evaluates the existing exported run;
it does not automatically become a review of a newly benchmarked model.
