# Completion review

This branch preserves the locally committed Phase 4 work (`8007229`) and the
verification work from PR #17, and adds the reliability fixes below.

## Fixes

- Migration 004 adds a unique attempt token to idempotent operations. The agent
  generates a new token for each execution. Commit locks and checks the current
  token, state and unexpired lease before creating any ledger, escalation, audit
  or outbox records. A stale failure cannot release another attempt's lease.
- Background job completion, failure and renewal require the current worker ID,
  monotonic lease generation and unexpired lease. Even the same worker ID cannot reclaim an
  active job. Stale attempts return `lease_lost` without acknowledging the message
  or marking the replacement's notification failed.
- Worker execution deadlines are treated as budgets, not cancellation. Running
  threads retain a renewed lease until they settle; overruns are logged. Lost
  ownership drains the outstanding call before accepting more work. External
  adapters must provide bounded I/O and durable provider-side event-ID deduplication;
  only local recording and disabled adapters are currently supported. An indefinitely
  hung adapter can still delay graceful shutdown; Python threads cannot be killed safely.
- Staging provides production authentication configuration to migration, outbox
  and worker services. Compose `!override` replaces the base public API port with
  loopback only (requires Docker Compose 2.24.4 or newer).
- CI validates merged staging settings and builds/runs container migration and
  one worker poll against PostgreSQL and Redis.

## Verification

- Ruff lint passed; strict MyPy passed for 69 source files.
- Full suite on commit `19d88a7`: **96 passed, 0 skipped, 83.63% coverage**, with real
  PostgreSQL 17 and Redis 7 containers. Includes stale-operation, stale-job and
  execution-budget regressions. CI subsequently exposed NumPy typing differences;
  explicit float32 array returns and string dictionary keys address those differences.
- Merged staging configuration passed all four production Settings validations;
  exactly one API port mapping exists, on `127.0.0.1`.
- Local full-suite and Docker attempts initially hit host disk exhaustion and a
  Docker read-only storage error. Only review-created cache files were removed;
  Docker was restarted and verification retried. Final results will be recorded here.

## Release and migration

Stop API and worker processes, back up PostgreSQL, run `python -m orderpulse.cli db migrate`,
then start all services with the new version. Do not mix old and new writers during
deployment: old code does not enforce fencing. Existing completed operations replay
normally; unfinished operations reacquire a fresh token after their lease expires.
Migration 004 is additive. Rollback to the old application also restores its stale-writer
defect, so prefer fixing forward.

## Acceptance limits

Engineering verification does not complete the independent human evaluation or
establish production ML quality. The Phase 4 report records 0/36 human reviews,
unmet PR-AUC/F1 and local-LLM accuracy/latency targets, and no cloud deployment.
The active champion remains v2; candidate models are not silently promoted.
No external-provider credentials, paid cloud account, human judgments or new
unseen delivery dataset were supplied during this review. These remain explicit
acceptance work; the project must not be represented as fully production approved.
