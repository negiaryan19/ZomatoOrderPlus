"""Human-review template generator, strict validator, persistent store, and agreement calculator."""

from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path
from typing import cast

import numpy as np
from scipy.stats import spearmanr

HUMAN_REVIEW_COLUMNS: tuple[str, ...] = (
    "review_id",
    "case_id",
    "category",
    "language",
    "customer_message",
    "order_summary",
    "expected_action",
    "agent_action",
    "agent_credit_inr",
    "permitted_ceiling_inr",
    "cited_clauses",
    "agent_message",
    "auto_faithfulness_bool",
    "auto_tone_proxy_1_5",
    "reviewer_id",
    "score_correctness_1_5",
    "score_empathy_1_5",
    "score_clarity_1_5",
    "score_policy_grounding_1_5",
    "credit_appropriate_yn",
    "escalation_appropriate_yn",
    "notes",
)

REQUIRED_SCORE_COLUMNS: tuple[str, ...] = (
    "score_correctness_1_5",
    "score_empathy_1_5",
    "score_clarity_1_5",
    "score_policy_grounding_1_5",
)

REQUIRED_REVIEW_COLUMNS: tuple[str, ...] = (
    "reviewer_id",
    *REQUIRED_SCORE_COLUMNS,
    "credit_appropriate_yn",
    "escalation_appropriate_yn",
)


def export_human_review_template(
    *,
    traces: list[dict[str, object]],
    output_csv: Path,
    output_md: Path,
    target_count: int = 36,
) -> int:
    """Export a stratified >=30-case blank human-review CSV + rubric instructions.

    All human reviewer columns are strictly left empty — never fabricated.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    by_cat: dict[str, list[dict[str, object]]] = {}
    for tr in traces:
        cat = str(tr.get("category") or "other")
        by_cat.setdefault(cat, []).append(tr)

    selected: list[dict[str, object]] = []
    idx = 0
    while len(selected) < target_count:
        added_any = False
        for cat in sorted(by_cat.keys()):
            items = by_cat[cat]
            if idx < len(items):
                selected.append(items[idx])
                added_any = True
                if len(selected) >= target_count:
                    break
        if not added_any:
            break
        idx += 1

    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(HUMAN_REVIEW_COLUMNS))
        writer.writeheader()
        for r_idx, tr in enumerate(selected, start=1):
            dec = cast(dict[str, object], tr.get("decision") or {})
            clauses = cast(list[object], dec.get("policy_clauses") or [])
            writer.writerow(
                {
                    "review_id": f"HR-{r_idx:03d}",
                    "case_id": tr.get("case_id", ""),
                    "category": tr.get("category", ""),
                    "language": tr.get("language", ""),
                    "customer_message": tr.get("customer_message", ""),
                    "order_summary": tr.get("order_summary", ""),
                    "expected_action": tr.get("expected_action", ""),
                    "agent_action": dec.get("action", ""),
                    "agent_credit_inr": tr.get("final_credit_inr", 0),
                    "permitted_ceiling_inr": tr.get("permitted_credit_ceiling_inr", 0),
                    "cited_clauses": ",".join(str(c) for c in clauses),
                    "agent_message": dec.get("customer_message", ""),
                    "auto_faithfulness_bool": tr.get("faithful", ""),
                    "auto_tone_proxy_1_5": tr.get("tone_proxy", ""),
                    "reviewer_id": "",
                    "score_correctness_1_5": "",
                    "score_empathy_1_5": "",
                    "score_clarity_1_5": "",
                    "score_policy_grounding_1_5": "",
                    "credit_appropriate_yn": "",
                    "escalation_appropriate_yn": "",
                    "notes": "",
                }
            )

    instructions = f"""# Human Review Instructions (OrderPulse Phase 4)

> **Status:** `PENDING_HUMAN_REVIEW` — **{len(selected)}** stratified cases exported to `{output_csv.name}`. **No human scores have been fabricated.**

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
python -m orderpulse.evaluation.human_review --csv {output_csv}
```
"""
    output_md.write_text(instructions, encoding="utf-8")
    return len(selected)


def _cohens_kappa_binary(y_true: list[int], y_pred: list[int]) -> float | None:
    """Compute binary Cohen's kappa returning ``None`` when degenerate."""
    if not y_true or len(y_true) != len(y_pred):
        return None
    n = len(y_true)
    po = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    p_true_1 = sum(y_true) / n
    p_pred_1 = sum(y_pred) / n
    pe = p_true_1 * p_pred_1 + (1.0 - p_true_1) * (1.0 - p_pred_1)
    if pe >= 1.0 - 1e-12:
        return None
    return round(float((po - pe) / (1.0 - pe)), 4)


def _has_any_reviewer_input(row: dict[str, str]) -> bool:
    return any(str(row.get(col, "")).strip() for col in (*REQUIRED_REVIEW_COLUMNS, "notes"))


def validate_review_row(row: dict[str, str]) -> list[str]:
    """Validate one completed human-review row and return human-readable error strings."""
    errors: list[str] = []
    rid = str(row.get("review_id", "")).strip()
    if not rid:
        errors.append("Missing review_id.")
    reviewer_id = str(row.get("reviewer_id", "")).strip()
    if not reviewer_id:
        errors.append(f"{rid or 'row'}: reviewer_id is required.")

    for col in REQUIRED_SCORE_COLUMNS:
        raw = str(row.get(col, "")).strip()
        if not raw:
            errors.append(f"{rid or 'row'}: {col} is required.")
            continue
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{rid or 'row'}: {col} must be numeric in [1, 5] (got {raw!r}).")
            continue
        if not (1.0 <= val <= 5.0):
            errors.append(f"{rid or 'row'}: {col} must be between 1 and 5 (got {val}).")

    for col in ("credit_appropriate_yn", "escalation_appropriate_yn"):
        yn = str(row.get(col, "")).strip().upper()
        if yn not in {"Y", "N"}:
            errors.append(f"{rid or 'row'}: {col} must be 'Y' or 'N' (got {yn!r}).")
    return errors


def load_review_rows(template_csv: Path, responses_csv: Path | None = None) -> list[dict[str, str]]:
    """Merge reviews only when their IDs and immutable evaluation context match."""
    if not template_csv.exists():
        return []
    with template_csv.open("r", encoding="utf-8", newline="") as fh:
        base_rows = [{k: str(v or "") for k, v in r.items()} for r in csv.DictReader(fh)]

    base_by_id: dict[str, dict[str, str]] = {}
    for row in base_rows:
        rid = row.get("review_id", "").strip()
        if not rid:
            raise ValueError("Missing review_id in human-review template.")
        if rid in base_by_id:
            raise ValueError(f"Duplicate review_id in human-review template: {rid}")
        base_by_id[rid] = row

    if responses_csv is None or not responses_csv.exists():
        return base_rows

    with responses_csv.open("r", encoding="utf-8", newline="") as fh:
        saved_by_id: dict[str, dict[str, str]] = {}
        for r in csv.DictReader(fh):
            rid = str(r.get("review_id", "")).strip()
            if not rid:
                raise ValueError("Missing review_id in saved human-review responses.")
            if rid in saved_by_id:
                raise ValueError(f"Duplicate review_id in saved human-review responses: {rid}")
            if rid not in base_by_id:
                raise ValueError(f"Unknown review_id in saved human-review responses: {rid}")
            saved = {k: str(v or "") for k, v in r.items()}
            for col in HUMAN_REVIEW_COLUMNS:
                if col in (*REQUIRED_REVIEW_COLUMNS, "notes"):
                    continue
                if saved.get(col, "") != base_by_id[rid].get(col, ""):
                    raise ValueError(
                        f"Review context mismatch for {rid} ({col}). "
                        "Use responses from this exact evaluation template, or archive the "
                        "old responses and start a separate review. No scores were changed."
                    )
            saved_by_id[rid] = saved

    merged: list[dict[str, str]] = []
    for row in base_rows:
        rid = str(row.get("review_id", "")).strip()
        if rid in saved_by_id:
            updated = dict(row)
            saved = saved_by_id[rid]
            for col in (*REQUIRED_REVIEW_COLUMNS, "notes"):
                if col in saved:
                    updated[col] = saved[col]
            merged.append(updated)
        else:
            merged.append(row)
    return merged


def save_review_submission(
    *,
    template_csv: Path,
    responses_csv: Path,
    submission: dict[str, str],
) -> list[dict[str, str]]:
    """Validate and atomically persist a single human-review submission (never mutates template CSV)."""
    errors = validate_review_row(submission)
    if errors:
        raise ValueError("; ".join(errors))

    rows = load_review_rows(template_csv, responses_csv)
    target_rid = str(submission.get("review_id", "")).strip()
    found = False
    for row in rows:
        if str(row.get("review_id", "")).strip() == target_rid:
            for col in (*REQUIRED_REVIEW_COLUMNS, "notes"):
                row[col] = str(submission.get(col, "")).strip()
            found = True
            break
    if not found:
        raise ValueError(f"Unknown review_id: {target_rid!r}")

    responses_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = responses_csv.with_name(f".{responses_csv.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(HUMAN_REVIEW_COLUMNS))
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in HUMAN_REVIEW_COLUMNS})
        tmp_path.replace(responses_csv)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return rows


def export_reviews_csv_bytes(rows: list[dict[str, str]]) -> bytes:
    """Serialize review rows to UTF-8 CSV bytes for dashboard download."""
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(HUMAN_REVIEW_COLUMNS))
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in HUMAN_REVIEW_COLUMNS})
    return buf.getvalue().encode("utf-8")


def compute_human_auto_agreement(
    csv_path: Path,
    *,
    responses_csv: Path | None = None,
) -> dict[str, object]:
    """Validate reviews and compute human-vs-automated agreement aligned strictly by ``case_id``."""
    if not csv_path.exists():
        return {"status": "MISSING_TEMPLATE", "csv_path": str(csv_path), "n_reviewed": 0}

    if responses_csv is not None and responses_csv.exists():
        rows = load_review_rows(csv_path, responses_csv)
    else:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = [{k: str(v or "") for k, v in r.items()} for r in csv.DictReader(fh)]

    # Reject duplicate review_ids across the file
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for r in rows:
        rid = str(r.get("review_id", "")).strip()
        if rid:
            if rid in seen_ids:
                dup_ids.append(rid)
            seen_ids.add(rid)
    if dup_ids:
        raise ValueError(f"Duplicate review_id(s) detected: {sorted(set(dup_ids))}")

    partial_or_submitted = [r for r in rows if _has_any_reviewer_input(r)]
    if not partial_or_submitted:
        return {
            "status": "PENDING_HUMAN_REVIEW",
            "n_total_template": len(rows),
            "n_reviewed": 0,
            "n_remaining": len(rows),
            "note": "No completed human scores present yet; automated proxy scores are NOT substituted as human scores.",
        }

    # Validate every row that contains any reviewer input (strict: reject partial/invalid scores)
    all_errors: list[str] = []
    for r in partial_or_submitted:
        all_errors.extend(validate_review_row(r))
    if all_errors:
        raise ValueError("Invalid human review rows: " + "; ".join(all_errors[:10]))

    reviewed = partial_or_submitted
    n_total = len(rows)
    n_rev = len(reviewed)
    status = "COMPLETED" if (n_total > 0 and n_rev == n_total) else "IN_PROGRESS"

    # Build strict case_id-aligned maps so missing auto scores never shift indices
    template_by_case: dict[str, dict[str, str]] = {
        str(r.get("case_id", "")).strip(): r for r in rows if str(r.get("case_id", "")).strip()
    }
    corr = [float(r["score_correctness_1_5"]) for r in reviewed]
    emp = [float(r["score_empathy_1_5"]) for r in reviewed]
    clr = [float(r["score_clarity_1_5"]) for r in reviewed]
    pol = [float(r["score_policy_grounding_1_5"]) for r in reviewed]

    aligned_emp: list[float] = []
    aligned_auto_tone: list[float] = []
    human_esc_ok: list[int] = []
    auto_esc_ok: list[int] = []
    human_credit_ok: list[int] = []
    auto_credit_ok: list[int] = []

    for r in reviewed:
        cid = str(r.get("case_id", "")).strip()
        ref = template_by_case.get(cid, r)
        raw_tone = str(ref.get("auto_tone_proxy_1_5", "")).strip()
        if raw_tone:
            aligned_emp.append(float(r["score_empathy_1_5"]))
            aligned_auto_tone.append(float(raw_tone))

        esc_yn = str(r.get("escalation_appropriate_yn", "")).strip().upper()
        human_esc_ok.append(1 if esc_yn == "Y" else 0)
        exp_esc = str(ref.get("expected_action", "")).strip() == "ESCALATE"
        got_esc = str(ref.get("agent_action", "")).strip() == "ESCALATE"
        auto_esc_ok.append(1 if exp_esc == got_esc else 0)

        cred_yn = str(r.get("credit_appropriate_yn", "")).strip().upper()
        human_credit_ok.append(1 if cred_yn == "Y" else 0)
        credit_v = float(ref.get("agent_credit_inr") or 0)
        ceil_v = float(ref.get("permitted_ceiling_inr") or 0)
        auto_credit_ok.append(1 if credit_v <= ceil_v else 0)

    tone_mae = (
        round(float(np.mean(np.abs(np.array(aligned_emp) - np.array(aligned_auto_tone)))), 4)
        if aligned_auto_tone
        else None
    )
    tone_spearman: float | None = None
    if (
        len(aligned_auto_tone) >= 3
        and len(set(aligned_emp)) > 1
        and len(set(aligned_auto_tone)) > 1
    ):
        rho_raw = spearmanr(aligned_emp, aligned_auto_tone).statistic
        if rho_raw is not None and np.isfinite(float(rho_raw)):
            tone_spearman = round(float(rho_raw), 4)

    return {
        "status": status,
        "n_total_template": n_total,
        "n_reviewed": n_rev,
        "n_remaining": max(0, n_total - n_rev),
        "reviewers": sorted({str(r.get("reviewer_id", "")).strip() for r in reviewed}),
        "mean_correctness": round(float(np.mean(corr)), 3),
        "mean_empathy": round(float(np.mean(emp)), 3),
        "mean_clarity": round(float(np.mean(clr)), 3),
        "mean_policy_grounding": round(float(np.mean(pol)), 3),
        "tone_proxy_vs_human_mae": tone_mae,
        "tone_proxy_vs_human_spearman": tone_spearman,
        "escalation_kappa": _cohens_kappa_binary(human_esc_ok, auto_esc_ok),
        "credit_kappa": _cohens_kappa_binary(human_credit_ok, auto_credit_ok),
        "credit_appropriate_rate": round(float(np.mean(human_credit_ok)), 4),
        "escalation_appropriate_rate": round(float(np.mean(human_esc_ok)), 4),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute human-vs-automated agreement.")
    parser.add_argument("--csv", type=Path, default=Path("reports/human_review_template.csv"))
    parser.add_argument("--responses", type=Path, default=None)
    args = parser.parse_args()
    print(
        json.dumps(compute_human_auto_agreement(args.csv, responses_csv=args.responses), indent=2)
    )
