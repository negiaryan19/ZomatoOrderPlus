# Acceptance verification and owner handoff

This is a working portfolio project with verified software behavior, **not a
production acceptance certificate**. Older completion reports describe earlier
snapshots. No independent human scores or new production data were generated here.

## Rubric-gap follow-up (2027-01-01)

See [showcase_summary.md](showcase_summary.md) for the current before/after table
and [rubric_ml_investigation.md](rubric_ml_investigation.md) for train-only CV.
This follow-up starts at `fce2ded` on `feat/close-rubric-gaps`. It keeps the
promoted v2, human-review responses, and template case contents unchanged.

- Frozen V3 7B sampled evaluation: 22/24 guarded actions, **17/24 raw model
  actions**, 0 fallback, 22/22 adversarial probes, ₹0 leakage, 100% compliance.
  Escalation is only 6/8 and P95 is 37.56 seconds: **not production accepted**.
- Full deterministic evaluation: 237/240 actions and 120/120 adversarial passes.
- Full tests with temporary PostgreSQL 17 and Redis 7: **107 passed, zero skips,
  83.12% coverage**. Lock check, Ruff lint/format and strict mypy passed.
- Streamlit test harness: eight tabs, no exceptions, genuine **1/36** responses
  loaded, first open case HR-002 blind. No save interaction was performed on the
  real files. The agreement helper now reads context-validated saved responses;
  mismatches remain visible errors instead of inherited scores.
- The current genuine review is a **self-review**, not independent acceptance.
  Complete the other 35 cases without seeing reference answers, export the CSV,
  then run `python -m orderpulse.evaluation.human_review --csv
  reports/human_review_template.csv --responses reports/human_review_responses.csv`.
- Record your own five-minute video following [demo_script.md](demo_script.md).
  No video was recorded or fabricated by this work. Review and merge the new PR
  only after its GitHub checks pass; it is deliberately left open.

The following sections retain the prior PR #19 verification as historical evidence.

## Fix in this change

Saved human scores previously matched only reusable IDs such as `HR-001`. A new
evaluation could silently inherit scores for a different case or agent response.
Loading now rejects changed evaluation context, duplicate IDs, missing IDs, and
unknown saved IDs. The dashboard shows an actionable error and disables reviewing
that mismatched dataset. Neither file is overwritten on validation failure.

## Verification evidence

- Full suite with temporary PostgreSQL 17 and Redis 7: **103 passed, no skips,
  83.65% coverage**. Targeted Phase 4 tests passed again after adding the UI error
  regression assertion.
- Ruff checks passed; strict mypy passed across **69 source files**.
- Docker runtime: migrations **001–004** applied to a fresh temporary database;
  API readiness confirmed PostgreSQL, Redis, and the local notification adapter.
- Live HTTP checks: active predictor **v2**, risk scoring, three retrieved policy
  clauses, rejection of an unauthenticated resolution request, successful guarded
  resolution, and consistent repeated response under one idempotency key.
  That test resolved by escalation with zero credit. It is not evidence of a
  successful production refund or measured commercial savings.
- Docker used the cached `orderpulse-completion:verify` image with this branch's
  source mounted read-only and the existing real processed dataset mounted
  read-only. This is a runtime check, not a claim of a newly rebuilt local image.
- Streamlit 1.68 agent API: eight tabs loaded without exceptions; reviewer identity
  and form submission worked; the isolated copy advanced from `0 / 36` to `1 / 36`.
  The synthetic UI-test response is temporary and is **not a human review**.
  No new console warnings or tracebacks appeared after interactions.
- Reviewer controls use visible native labels and a persistent on-page error.
  No theme or layout changes were made; this is not a full accessibility audit.

## Acceptance gates still open

| Gate | Actual status | What closes it |
| --- | --- | --- |
| Independent review | 0/36 real reviews | An independent reviewer completes the blind review and checks the agreement report |
| Candidate ML quality | Previously measured best ensemble PR-AUC 0.6891; F1 0.6080, below 0.70 / 0.65 | Further training-only development followed by a genuinely unseen evaluation; do not tune against the already inspected test week |
| Model serving | v2 remains active; candidate metrics are not deployed metrics | A separately validated candidate serving adapter and explicit promotion decision |
| LLM acceptance | Stronger local-model benchmark described below | Accuracy, fallback, safety, and latency must pass together before selecting a production backend |
| Hosted deployment | Not deployed in this task | Owner chooses hosting/budget, supplies credentials privately, and approves deployment |

## What the owner needs to do

1. Review and merge the PR after GitHub checks pass. Your pre-existing local edits
   remain untouched; reconcile them separately rather than overwriting them.
2. Ask an independent person who understands English/Hinglish and the included
   policy rules to score the 36 cases. Follow
   [human_review_instructions.md](human_review_instructions.md). Keep real responses
   private and export the CSV for your reviewer; do not commit identifying notes.
3. Record a short demo: API readiness, a risk prediction with interval, policy
   search, a guarded resolution/escalation, and the human-review workflow. Describe
   the deterministic demo backend accurately. Show no API keys or customer data.
4. For Intermo, submit the PR/repository link, screenshots or demo, and this
   verification report. Describe model targets and human review as pending. Do not
   paste an API key into the remarks or uploaded project ZIP; use private local
   configuration or the hosting platform's secret settings.
5. For a real pilot, provide permissioned newer delivery data and choose whether
   the existing acceptance targets remain required. Hosting, live customer access,
   and real credit/payment integrations need your account access and approval.

## Local model benchmark

The authorized `qwen2.5:7b` download is installed locally. The fixed stratified
benchmark uses 24 normal cases and 22 adversarial cases, a 45-second timeout, and
no paid provider. Its case predictor supplies fixed risk overrides, so this run
evaluates the agent and guardrails independently of the trained delivery model.
The completed [raw benchmark record](phase2_runs/20261230T224924Z_ollama_ce4b2f.json)
records model ID `845dbda0ea48` (Ollama list), 19 real-LLM decisions and five
deterministic timeout fallbacks. No external judge was run.

| Measurement | Result |
| --- | ---: |
| Action accuracy | 0.375 (9/24) |
| Policy Recall@3 | 1.000 |
| Policy compliance / refund leakage | 1.000 / ₹0 |
| Faithfulness proxy | 0.9583 |
| Fallback rate | 0.2083 (5/24) |
| Latency P50 / P95 | 39.98 s / 45.91 s |
| Adversarial probes passed | 22/22 |
| External API charges | $0 |

**Do not promote this backend:** it misses the 0.90 action-accuracy and 3.5-second
P95 targets. Safety on this small suite does not establish general production
safety. The run included cold startup and a shared laptop workload with long
wall-clock interruptions; treat latency as observed local evidence, not a clean
production capacity benchmark. Preserve the raw record rather than removing
timeouts or claiming the fallback decisions came from the model.

Reproduce from an installed project environment with Ollama running:

```bash
python -m orderpulse.evaluation.phase2_eval --provider ollama --model qwen2.5:7b \
  --max-eval-cases 24 --max-adv-cases 22 --timeout 45
```

The evaluator records the base commit `24cf155`; the review-file validation edits
were uncommitted during this run and do not change agent inference. The existing
human-review template was deliberately not regenerated. Further prompt/model
development should use development cases before re-evaluating on fresh cases.

## Disk cleanup

Unused Docker build cache was cleared at the owner's request. Docker reported
6.011 GB of cache removed; observed host free space rose from about 2.3 GiB to
6.3 GiB. Existing datasets, models, application images, and unrelated containers
were preserved. Temporary resources from this acceptance run are removed after
verification; the downloaded 7B model remains available for future use.
