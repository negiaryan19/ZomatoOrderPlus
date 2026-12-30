# OrderPulse Phase 4 — Human Review Status Report

> **Canonical Status:** **`PENDING_HUMAN_REVIEW`** (`0 / 36` cases completed). **Zero human scores have been fabricated, prefilled, or substituted with automated proxy scores.**

## 1. Template & Storage Separation

- **Initial blank template (untouched):** [human_review_template.csv](human_review_template.csv) (`36` stratified cases across all 12 categories and both English & Hinglish; SHA-256 preserved).
- **Persistent reviewer submissions path (git-ignored):** `reports/human_review_responses.csv` — created atomically only when a real reviewer submits an assessment via the dashboard workspace; never mutates the blank template and never commits private review notes.
- **Rubric instructions:** [human_review_instructions.md](human_review_instructions.md).

## 2. Defects Fixed in [human_review.py](../orderpulse/evaluation/human_review.py)

1. **Lifecycle status machine fixed:**
   - `0` completed cases → **`PENDING_HUMAN_REVIEW`**
   - `1 .. N-1` completed cases → **`IN_PROGRESS`** *(previously returned `COMPLETED` even with 1 row!)*
   - `N / N` completed cases → **`COMPLETED`**
2. **Strict input validation (`validate_review_row`):** Requires non-empty `reviewer_id`, all four numeric scores (`correctness`, `empathy`, `clarity`, `policy_grounding`) strictly in `[1, 5]`, and `Y`/`N` for both `credit_appropriate_yn` and `escalation_appropriate_yn`.
3. **Duplicate & malformed rejection:** Rejects duplicate `review_id`s, partial rows with missing required fields, non-numeric scores, and out-of-range values with clear `ValueError` diagnostics.
4. **Strict `case_id` alignment:** Replaced positional slicing (`emp[:len(auto_tone)]`) with dictionary lookup keyed strictly by `case_id` so missing automated proxy fields never shift alignment (verified in `test_human_review_status_lifecycle_validation_and_case_alignment`).
5. **Atomic non-destructive persistence:** `save_review_submission()` writes via temp-file rename to `reports/human_review_responses.csv` and leaves `human_review_template.csv` byte-identical.

## 3. New Blind Streamlit Workspace (`dashboard/app.py` → Tab 8: `"Human Review Workspace"`)

- Displays customer complaint, order summary/delivery timeline, agent action, proposed credit, cited clauses, and agent response.
- **Blind mode enforced:** `Expected action`, `Auto faithfulness`, and `Auto tone proxy (1-5)` remain **strictly hidden** until after the reviewer submits an independent assessment for that case.
- Controls: pseudonymized reviewer identity, four `1–5` ratings + two `Yes/No` judgments (all **blank by default**), notes, **`Save and next`**, **`Previous case`**, **`Resume next open`**, progress bar, live agreement summary, and **`Export reviews CSV`**.
- **Verified:** `AppTest` submission into temp `REPORTS_DIR` persisted `1 / 36` (`In progress` / `IN_PROGRESS`) across a fresh `AppTest` reload while leaving `reports/human_review_responses.csv` absent in the repo.
- **Remaining action (manual):** A real human reviewer must score all `36` cases in the `"Human Review Workspace"` tab to produce verified human tone, correctness, empathy, clarity, policy-grounding, and Cohen's kappa agreement metrics.
