# Rubric-gap verification and handoff

## Scope and preservation

- Base: `origin/main` at `fce2ded` (PR #20). Feature branch:
  `feat/close-rubric-gaps`; implementation prepared in an isolated worktree.
- Pre-sync tracked copies were backed up and retained in stash
  `pre-pr20-local-copies-and-index`. Dockerfile/Makefile matched main; other
  local copies differed, so they were not discarded as identical.
- A durable private backup is under
  `reports/private_reviews/rubric-backup-20261231T181637Z/` in the original
  checkout (git-ignored). Untracked `.agents/`, `.claude/`, processed data, and
  `reports/phase2_runs/20261227*` were preserved. Original checkout is on main.
- Genuine review response SHA-256, unchanged:
  `1b76a006e387567170142f2e3f2dcbd1db168b40232a474a3117a622d7ceaf54`.
- Promoted model SHA-256, unchanged v2:
  `4251857d4e98cc0fa8e9ce29cf582e091b51eda239e6a146c57c456bb6f01776`.
- The review template was not regenerated or edited. The pre-sync copy uses
  CRLF; checkout uses LF. All 36 parsed rows are identical. Current tracked
  template SHA-256 is
  `200d37e4bc4bf7c543ca562d88ebca4e767173d76df5dc911222d844a89fb0d6`.
  The context-bound review loader accepts the genuine saved response.
- No diff to `artifacts/models/promoted.json`, the human template, or
  `orderpulse/agent/guardrails.py`. No human scores or demo video were generated.

## Local checks (2027-01-01)

| Check | Result |
| --- | --- |
| `uv lock --check` | PASS, 248 packages resolved; lock unchanged |
| `ruff check orderpulse tests dashboard` | PASS |
| `ruff format --check orderpulse tests dashboard` | PASS, 87 files |
| `mypy --strict orderpulse/` | PASS, 70 source files |
| `pytest -q --cov=orderpulse -rs` | **107 passed, 0 failures, 0 errors, 0 skips; 83.12% coverage** |
| Disposable services | Real `postgres:17-alpine` and `redis:7-alpine`; removed after tests |
| Streamlit AppTest, saved genuine responses | Eight tabs, zero exceptions, **1/36**, next open **HR-002 blind**; CSV hashes unchanged across the check |
| Human context-mismatch regression | PASS: mismatched context fails visibly; no score carry-over |
| Dev/eval isolation regression | PASS: dev run cannot read invalid held-out files or export the review template; dev rows excluded from dashboard benchmarks |

Local checks use Python 3.12.12 in the existing non-iCloud environment. GitHub CI
installs dependencies from the lock and additionally builds/smoke-tests the
production Docker image. Local Docker verification here is the service-backed
suite, not a claim that a new application image was built locally.

## Evidence and limits

- [Current before/after summary](showcase_summary.md)
- [LLM runs, raw versus guarded accuracy, and limitations](llm_comparison.md)
- [Training-only ML protocol and results](rubric_ml_investigation.md)
- [Raw fold metrics](rubric_ml_cv.json)
- [Raw agent run records](phase2_runs/)

The new measurements retain base SHA `fce2ded` because they ran before the
feature commit. Prompt hashes distinguish development revisions. The checked-in
code and latency context record provide the frozen inference source fingerprint.
No paid provider was contacted; external providers are explicitly `NOT_RUN`.

## Owner steps

1. Review the PR and its GitHub **OrderPulse CI / check** result; merge only when
   satisfied. This work does not merge the PR automatically.
2. Open **Human Review Workspace**, use `aryan-self-review`, resume **HR-002**,
   keep blind mode, and score the remaining **35** cases yourself. Submit only
   genuine judgments, export the response CSV, and keep it private.
3. Run the agreement helper after export:

   ```bash
   python -m orderpulse.evaluation.human_review \
     --csv reports/human_review_template.csv \
     --responses reports/human_review_responses.csv
   ```

4. Record a real five-minute walkthrough using [demo_script.md](demo_script.md).
   Do not expose keys or identifying customer data. Show the served v2 and label
   offline versus real-model demonstrations accurately.
5. Self-review completion is not independent validation. For that rubric gate,
   arrange an independent reviewer. Production acceptance also needs better
   escalation/latency, additional training-only development plus unseen data,
   and an explicit promotion/deployment decision. No 100/100 score is promised.
