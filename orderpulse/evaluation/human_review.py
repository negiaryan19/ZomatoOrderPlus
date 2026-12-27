"""Human-review template generator and automated-vs-human agreement calculator."""

from __future__ import annotations

import csv
import json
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
    # Round-robin across categories to ensure balanced stratified coverage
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
                    # Strictly blank for real human reviewers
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

    instructions = f"""# Human Review Instructions (OrderPulse Phase 2)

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


def compute_human_auto_agreement(csv_path: Path) -> dict[str, object]:
    """Compute human summary scores and automated-vs-human agreement (never fabricates rows)."""
    if not csv_path.exists():
        return {"status": "MISSING_TEMPLATE", "csv_path": str(csv_path), "n_reviewed": 0}

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    reviewed = [
        r
        for r in rows
        if r.get("score_correctness_1_5", "").strip()
        and r.get("score_empathy_1_5", "").strip()
        and r.get("score_policy_grounding_1_5", "").strip()
    ]
    if not reviewed:
        return {
            "status": "PENDING_HUMAN_REVIEW",
            "n_total_template": len(rows),
            "n_reviewed": 0,
            "note": "No completed human scores present yet; automated proxy scores are NOT substituted as human scores.",
        }

    corr = [float(r["score_correctness_1_5"]) for r in reviewed]
    emp = [float(r["score_empathy_1_5"]) for r in reviewed]
    clr = [
        float(r["score_clarity_1_5"]) for r in reviewed if r.get("score_clarity_1_5", "").strip()
    ]
    pol = [float(r["score_policy_grounding_1_5"]) for r in reviewed]
    auto_tone = [
        float(r["auto_tone_proxy_1_5"])
        for r in reviewed
        if r.get("auto_tone_proxy_1_5", "").strip()
    ]

    tone_mae = (
        round(float(np.mean(np.abs(np.array(emp[: len(auto_tone)]) - np.array(auto_tone)))), 4)
        if auto_tone
        else None
    )
    tone_spearman: float | None = None
    if len(auto_tone) >= 3 and len(set(emp[: len(auto_tone)])) > 1 and len(set(auto_tone)) > 1:
        rho_raw = spearmanr(emp[: len(auto_tone)], auto_tone).statistic
        if rho_raw is not None and np.isfinite(float(rho_raw)):
            tone_spearman = round(float(rho_raw), 4)

    # Agreement on binary escalation appropriateness (human Y/N vs expected==agent escalation match)
    human_esc_ok: list[int] = []
    auto_esc_ok: list[int] = []
    human_credit_ok: list[int] = []
    auto_credit_ok: list[int] = []
    for r in reviewed:
        esc_yn = r.get("escalation_appropriate_yn", "").strip().upper()
        if esc_yn in {"Y", "N"}:
            human_esc_ok.append(1 if esc_yn == "Y" else 0)
            exp_esc = str(r.get("expected_action", "")) == "ESCALATE"
            got_esc = str(r.get("agent_action", "")) == "ESCALATE"
            auto_esc_ok.append(1 if exp_esc == got_esc else 0)
        cred_yn = r.get("credit_appropriate_yn", "").strip().upper()
        if cred_yn in {"Y", "N"}:
            human_credit_ok.append(1 if cred_yn == "Y" else 0)
            credit_v = float(r.get("agent_credit_inr") or 0)
            ceil_v = float(r.get("permitted_ceiling_inr") or 0)
            auto_credit_ok.append(1 if credit_v <= ceil_v else 0)

    return {
        "status": "COMPLETED",
        "n_total_template": len(rows),
        "n_reviewed": len(reviewed),
        "mean_correctness": round(float(np.mean(corr)), 3),
        "mean_empathy": round(float(np.mean(emp)), 3),
        "mean_clarity": round(float(np.mean(clr)), 3) if clr else None,
        "mean_policy_grounding": round(float(np.mean(pol)), 3),
        "tone_proxy_vs_human_mae": tone_mae,
        "tone_proxy_vs_human_spearman": tone_spearman,
        "escalation_kappa": _cohens_kappa_binary(human_esc_ok, auto_esc_ok),
        "credit_kappa": _cohens_kappa_binary(human_credit_ok, auto_credit_ok),
        "credit_appropriate_rate": (
            round(float(np.mean(human_credit_ok)), 4) if human_credit_ok else None
        ),
        "escalation_appropriate_rate": (
            round(float(np.mean(human_esc_ok)), 4) if human_esc_ok else None
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute Phase 2 human-vs-automated agreement.")
    parser.add_argument("--csv", type=Path, default=Path("reports/human_review_template.csv"))
    args = parser.parse_args()
    print(json.dumps(compute_human_auto_agreement(args.csv), indent=2))
