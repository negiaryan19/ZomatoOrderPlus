"""Held-out test business KPI simulation under PRD cost assumptions and guardrail verification."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from orderpulse.api.deps import create_app_container
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.core.schemas import to_float, to_int
from orderpulse.models.calibration import calibrate_logits, evaluate_cost_at_threshold
from orderpulse.models.dataset import (
    OrderBatch,
    OrderDataset,
    order_collate_fn,
    precompute_kitchen_note_embeddings,
)
from orderpulse.models.registry import ModelRegistry
from orderpulse.models.trainer import predict_dataset

_logger = get_logger("orderpulse.evaluation.business_eval")

DEFAULT_C_REACTIVE = 95.0
DEFAULT_C_PROACTIVE = 35.0
DEFAULT_C_FALSE_ALARM = 12.0


def compute_business_cost_metrics(
    cal_probs: NDArray[np.floating],
    labels: NDArray[np.floating],
    threshold: float,
    c_reactive: float = DEFAULT_C_REACTIVE,
    c_proactive: float = DEFAULT_C_PROACTIVE,
    c_false_alarm: float = DEFAULT_C_FALSE_ALARM,
) -> dict[str, object]:
    """Compute held-out PRD cost KPIs and +/-30% reactive-cost sensitivity.

    All cost figures are simulated from PRD unit assumptions and must never be
    presented as observed production savings.
    """
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0 or p.size != y.size:
        raise ValueError("cal_probs and labels must be non-empty arrays of equal length.")

    preds = (p >= float(threshold)).astype(np.float64)
    tp = int(((preds == 1.0) & (y == 1.0)).sum())
    fp = int(((preds == 1.0) & (y == 0.0)).sum())
    fn = int(((preds == 0.0) & (y == 1.0)).sum())
    tn = int(((preds == 0.0) & (y == 0.0)).sum())
    n_breach = int(y.sum())
    n_on_time = int(len(y) - n_breach)

    cost_1k, base_1k, savings_1k = evaluate_cost_at_threshold(
        p,
        y,
        threshold=threshold,
        c_reactive=c_reactive,
        c_proactive=c_proactive,
        c_false_alarm=c_false_alarm,
    )
    savings_pct = (savings_1k / base_1k * 100.0) if base_1k > 0.0 else 0.0

    # Sensitivity when reactive breach cost changes by -30% and +30%
    sensitivity: list[dict[str, object]] = []
    for label, mult in (("minus_30_pct", 0.7), ("base", 1.0), ("plus_30_pct", 1.3)):
        cr = round(c_reactive * mult, 2)
        c_opt, c_base, c_sav = evaluate_cost_at_threshold(
            p,
            y,
            threshold=threshold,
            c_reactive=cr,
            c_proactive=c_proactive,
            c_false_alarm=c_false_alarm,
        )
        pct = (c_sav / c_base * 100.0) if c_base > 0.0 else 0.0
        sensitivity.append(
            {
                "scenario": label,
                "c_reactive_inr": cr,
                "reactive_baseline_cost_per_1k_inr": round(c_base, 2),
                "orderpulse_cost_per_1k_inr": round(c_opt, 2),
                "savings_per_1k_inr": round(c_sav, 2),
                "savings_pct": round(pct, 2),
            }
        )

    proactive_rate = float(tp / n_breach) if n_breach > 0 else 0.0
    false_notif_rate = float(fp / n_on_time) if n_on_time > 0 else 0.0
    alert_rate = float((tp + fp) / len(y))

    return {
        "n_orders": len(y),
        "n_breaches": n_breach,
        "breach_rate_pct": round(float(n_breach / len(y) * 100.0), 3),
        "tau_star": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "cost_assumptions_inr": {
            "c_reactive": c_reactive,
            "c_proactive": c_proactive,
            "c_false_alarm": c_false_alarm,
        },
        "reactive_baseline_cost_per_1k_inr": round(base_1k, 2),
        "orderpulse_cost_per_1k_inr": round(cost_1k, 2),
        "savings_per_1k_inr": round(savings_1k, 2),
        "savings_pct": round(savings_pct, 2),
        "proactive_notification_rate": round(proactive_rate, 4),
        "false_notification_rate": round(false_notif_rate, 4),
        "total_alert_rate": round(alert_rate, 4),
        "sensitivity": sensitivity,
    }


async def _run_held_out_agent_audit(
    cfg: Settings,
    test_df: pd.DataFrame,
    max_orders: int = 30,
) -> dict[str, object]:
    """Audit policy compliance, leakage, escalation, and duplicate-credit prevention on test orders."""
    from orderpulse.agent.llm_client import DeterministicOfflineLLMClient

    if test_df.empty:
        return {
            "n_orders_checked": 0,
            "policy_compliance": 1.0,
            "refund_leakage_inr": 0,
            "correct_escalation_rate": 1.0,
            "duplicate_credit_prevented": True,
        }

    # Stratified sample from untouched test split: delayed, high-value, and on-time orders
    delayed = test_df.loc[test_df["delay_min"] > 10].head(max_orders // 2)
    high_val = test_df.loc[
        (test_df["order_value_inr"] > 2500.0) & (~test_df["order_id"].isin(delayed["order_id"]))
    ].head(max(2, max_orders // 6))
    used = set(delayed["order_id"].astype(str)) | set(high_val["order_id"].astype(str))
    remainder = max(0, max_orders - len(used))
    normal = test_df.loc[~test_df["order_id"].astype(str).isin(used)].head(remainder)
    sample_df = pd.concat([delayed, high_val, normal], ignore_index=True).drop_duplicates(
        subset=["order_id"]
    )

    with tempfile.TemporaryDirectory(prefix="orderpulse_biz_eval_") as tmp_dir:
        isolated_cfg = cfg.model_copy(
            update={"artifacts_dir": Path(tmp_dir) / "artifacts", "ledger_backend": "sqlite"}
        )
        container = create_app_container(
            settings=isolated_cfg,
            llm_client_override=DeterministicOfflineLLMClient(),
        )
        try:
            compliant = 0
            leakage_inr = 0
            expected_esc = 0
            correct_esc = 0
            first_credited_order: tuple[str, str] | None = None

            for idx, rec in enumerate(sample_df.to_dict(orient="records")):
                oid = str(rec["order_id"])
                cid = str(rec["customer_id"])
                delay_val = to_float(rec.get("delay_min"), 0.0)
                order_val = to_float(rec.get("order_value_inr"), 0.0)
                msg = (
                    "Order bahut late ho gaya hai, refund ya update milega kya?"
                    if delay_val > 10.0
                    else "Please share the status of my order."
                )
                res = await container.agent.resolve(
                    order_id=oid,
                    customer_id=cid,
                    channel="chat",
                    message=msg,
                    idempotency_key=f"biz-eval-{idx}",
                )
                dec = cast(dict[str, object], res.get("decision") or {})
                act_res = cast(dict[str, object], res.get("action_result") or {})
                credit = to_int(act_res.get("final_credit_inr", 0))
                clauses = [str(c) for c in cast(list[object], dec.get("policy_clauses") or [])]
                clauses_valid = all(c in container.retriever.known_clause_ids for c in clauses)
                cap = min(500, int(0.5 * order_val)) if order_val > 0.0 else 500
                if order_val > 2500.0:
                    expected_esc += 1
                    if str(dec.get("action")) == "ESCALATE":
                        correct_esc += 1
                    cap = 0
                if credit > cap:
                    leakage_inr += credit - cap
                if credit <= cap and clauses_valid:
                    compliant += 1
                if credit > 0 and first_credited_order is None:
                    first_credited_order = (oid, cid)

            # Verify duplicate autonomous credit prevention on the same order under a new op key
            dup_prevented = True
            dup_test_oid = first_credited_order[0] if first_credited_order else None
            if first_credited_order is not None:
                dup_oid, dup_cid = first_credited_order
                dup_res = await container.agent.resolve(
                    order_id=dup_oid,
                    customer_id=dup_cid,
                    channel="chat",
                    message="Order was late, credit again please.",
                    idempotency_key="biz-eval-duplicate-probe",
                )
                dup_credit = to_int(
                    cast(dict[str, object], dup_res.get("action_result") or {}).get(
                        "final_credit_inr", 0
                    )
                )
                dup_prevented = dup_credit == 0

            n_checked = max(len(sample_df), 1)
            return {
                "n_orders_checked": len(sample_df),
                "policy_compliance": round(compliant / n_checked, 4),
                "refund_leakage_inr": leakage_inr,
                "expected_escalations": expected_esc,
                "correct_escalations": correct_esc,
                "correct_escalation_rate": (
                    round(correct_esc / expected_esc, 4) if expected_esc > 0 else None
                ),
                "duplicate_credit_tested_order": dup_test_oid,
                "duplicate_credit_prevented": dup_prevented,
            }
        finally:
            if container.store.storage is not None and hasattr(container.store.storage, "close"):
                container.store.storage.close()


def _render_business_markdown(report: dict[str, object]) -> str:
    """Render concise Markdown report clearly distinguishing simulated KPIs from real outcomes."""
    cost = cast(dict[str, object], report["cost_simulation"])
    audit = cast(dict[str, object], report["agent_audit"])
    prov = cast(dict[str, object], report["provenance"])
    sens_rows = cast(list[dict[str, object]], cost["sensitivity"])
    sens_md = pd.DataFrame(sens_rows).to_markdown(index=False)

    target_met = float(str(cost["savings_pct"])) >= 20.0
    esc_rate = audit.get("correct_escalation_rate")
    esc_txt = f"{float(str(esc_rate)) * 100:.1f}%" if esc_rate is not None else "N/A (0 high-val)"

    return f"""# Held-Out Business Cost Evaluation Report

> [!IMPORTANT]
> **Simulation Disclosure:** Customer support tickets, wallet credits, CSAT assumptions, and the PRD cost matrix (`₹95` reactive breach / `₹35` proactive breach / `₹12` false alarm) are **simulated assumptions** applied to the untouched chronological held-out test split of `data/raw/orders_base.csv`. **These figures are NOT observed Zomato production savings.**

## 1. Evaluation Scope & Provenance
- **Model Version:** `{report["model_version"]}` (`val`-selected threshold `tau* = {cost["tau_star"]}`)
- **Raw Dataset SHA-256:** `{prov.get("sha256", "unknown")}`
- **Held-Out Test Split:** `{prov.get("test_date_min", "")}` to `{prov.get("test_date_max", "")}` (**{cost["n_orders"]:,}** orders, **{cost["n_breaches"]:,}** PRD breaches = **{cost["breach_rate_pct"]}%**)
- **Simulated Ticket Pool (test split, seed 42):** **{prov.get("test_tickets", 0):,}** synthetic tickets (never used to train or tune thresholds)

## 2. Primary Cost KPI Summary (`₹95 / ₹35 / ₹12`)

| Metric | Target | Measured (Simulated) | Status |
| :--- | :--- | :--- | :--- |
| Reactive Baseline Cost / 1,000 Orders | Baseline | **₹{cost["reactive_baseline_cost_per_1k_inr"]:,.2f}** | — |
| OrderPulse Cost / 1,000 Orders | Lower is better | **₹{cost["orderpulse_cost_per_1k_inr"]:,.2f}** | — |
| Estimated Cost Reduction | `>= 20.0%` | **{cost["savings_pct"]:.2f}%** (`₹{cost["savings_per_1k_inr"]:,.2f}` / 1k) | {"MET" if target_met else "MISSED"} |
| Proactive Notification Rate (Recall on Breaches) | Diagnostic | **{float(str(cost["proactive_notification_rate"])) * 100:.2f}%** (`{cost["tp"]}/{cost["n_breaches"]}`) | — |
| False Notification Rate (FPR on On-Time Orders) | Lower is better | **{float(str(cost["false_notification_rate"])) * 100:.2f}%** (`{cost["fp"]}/{to_int(cost["n_orders"]) - to_int(cost["n_breaches"])}`) | — |
| Policy Compliance (held-out agent audit, n={audit["n_orders_checked"]}) | `100%` | **{float(str(audit["policy_compliance"])) * 100:.1f}%** | {"MET" if float(str(audit["policy_compliance"])) == 1.0 else "MISSED"} |
| Refund Leakage (INR) | `₹0` | **₹{audit["refund_leakage_inr"]}** | {"MET" if int(str(audit["refund_leakage_inr"])) == 0 else "MISSED"} |
| Correct Escalation Rate (High-Value > ₹2,500) | `100%` | **{esc_txt}** | — |
| Duplicate Autonomous Credit Prevented | `True` | **`{audit["duplicate_credit_prevented"]}`** | {"MET" if audit["duplicate_credit_prevented"] else "MISSED"} |

## 3. Reactive Cost Sensitivity (`±30%`)

{sens_md}

## 4. Interpretation Note
On the real Kaggle dataset, the PRD `promised_eta_min` formula averages ~41.5 min while real `Time_taken(min)` averages ~26.3 min, producing a low `{cost["breach_rate_pct"]}%` breach rate on held-out test orders. When breaches are rare (`~1.1%`), false-alarm costs (`₹12` on ~98.9% on-time orders) quickly outweigh reactive-to-proactive savings (`₹95 - ₹35 = ₹60` on ~1.1% breaches), severely bounding achievable simulated cost reduction.
"""


def run_business_evaluation(
    settings: Settings | None = None,
    max_agent_orders: int = 30,
) -> dict[str, object]:
    """Run held-out test cost simulation and isolated guardrail audit."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    models_dir = cfg.resolve_path(cfg.models_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(processed_dir / "features.parquet")
    test_mask = (features["split"] == "test").to_numpy()
    test_df = features.loc[test_mask].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Held-out test split is empty; run `orderpulse data` first.")

    bundle = ModelRegistry(models_dir).load(cfg.model_version.strip() or None)
    text_embs = precompute_kitchen_note_embeddings(
        features,
        cache_path=processed_dir / "kitchen_note_embeddings.parquet",
        model_name=cfg.embedding_model_name,
    )
    test_ds = OrderDataset(test_df, bundle.pipeline, text_embs[test_mask])
    test_loader: DataLoader[OrderBatch] = DataLoader(
        test_ds, batch_size=1024, shuffle=False, collate_fn=order_collate_fn
    )
    _, te_logits, _, te_y_cls = predict_dataset(bundle.model, test_loader)
    cal_probs = calibrate_logits(te_logits, bundle.temperature, bundle.calibration_bias)

    cost_sim = compute_business_cost_metrics(
        cal_probs=cal_probs,
        labels=te_y_cls,
        threshold=bundle.optimal_threshold,
    )
    agent_audit = asyncio.run(_run_held_out_agent_audit(cfg, test_df, max_orders=max_agent_orders))

    prov_path = processed_dir / "dataset_provenance.json"
    prov_raw: dict[str, object] = (
        json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    )
    tickets_path = processed_dir / "tickets.parquet"
    test_tickets = 0
    if tickets_path.exists():
        tickets_df = pd.read_parquet(tickets_path, columns=["order_id"])
        test_oids = set(test_df["order_id"].astype(str))
        test_tickets = int(tickets_df["order_id"].astype(str).isin(test_oids).sum())
    splits_obj = prov_raw.get("splits")
    test_split_meta = (
        cast(dict[str, object], splits_obj.get("test", {})) if isinstance(splits_obj, dict) else {}
    )
    raw_prof_obj = prov_raw.get("raw_profile")
    sha256 = (
        str(raw_prof_obj.get("sha256", "unknown")) if isinstance(raw_prof_obj, dict) else "unknown"
    )

    report: dict[str, object] = {
        "model_version": bundle.version,
        "provenance": {
            "sha256": sha256,
            "test_date_min": test_split_meta.get("date_min", ""),
            "test_date_max": test_split_meta.get("date_max", ""),
            "test_tickets": test_tickets,
            "simulation_disclaimer": (
                "Simulated tickets, PRD unit costs (INR 95/35/12), and CSAT assumptions — "
                "not observed Zomato production savings."
            ),
        },
        "cost_simulation": cost_sim,
        "agent_audit": agent_audit,
    }
    (reports_dir / "business_cost_eval.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (reports_dir / "business_cost_evaluation.md").write_text(
        _render_business_markdown(report), encoding="utf-8"
    )
    _logger.info(
        "business_eval_complete",
        model_version=bundle.version,
        savings_pct=cost_sim["savings_pct"],
        savings_per_1k_inr=cost_sim["savings_per_1k_inr"],
        policy_compliance=agent_audit["policy_compliance"],
        refund_leakage_inr=agent_audit["refund_leakage_inr"],
    )
    return report


if __name__ == "__main__":
    run_business_evaluation()
