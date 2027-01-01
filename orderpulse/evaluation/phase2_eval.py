"""Multi-provider Phase 2 evaluation runner across held-out cases and adversarial attacks."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast

import httpx
import numpy as np
import pandas as pd

from orderpulse.agent.graph import ResolutionAgentGraph
from orderpulse.agent.guardrails import InjectionGuard, validate_tool_call_args
from orderpulse.agent.llm_client import ProviderUnavailableError, build_llm_client
from orderpulse.agent.tools import AgentToolkit, OrderStore, OrderTimeline
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.core.protocols import LLMClient
from orderpulse.core.schemas import OrderFeatures, PolicyChunk, RiskPrediction, to_float, to_int
from orderpulse.evaluation.experiment_tracker import (
    compute_dataset_version,
    compute_policy_corpus_version,
    compute_prompt_version,
    create_run_record,
    get_git_commit_sha,
    save_run_record,
)
from orderpulse.evaluation.human_review import export_human_review_template
from orderpulse.evaluation.judge import (
    check_deterministic_faithfulness,
    run_independent_llm_judge,
    score_tone_empathy_proxy,
    summarize_guardrail_events,
)
from orderpulse.evaluation.phase2_data_builder import build_phase2_eval_sets
from orderpulse.rag.retriever import HybridRetriever

_logger = get_logger("orderpulse.evaluation.phase2_eval")


class _CasePredictor:
    """Case-calibrated predictor returning each benchmark order's scenario risk profile."""

    def __init__(self, overrides: dict[str, tuple[float, float]]) -> None:
        self.overrides = overrides

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        pred_d, prob = self.overrides.get(order.order_id, (5.0, 0.20))
        band = "HIGH" if prob >= 0.60 else ("MEDIUM" if prob >= 0.30 else "LOW")
        return RiskPrediction(
            order_id=order.order_id,
            predicted_delay_min=pred_d,
            sla_breach_probability=prob,
            risk_band=cast("Literal['LOW', 'MEDIUM', 'HIGH']", band),
            top_drivers=[f"weather={order.weather}", f"traffic={order.traffic_density}"],
            model_version="orderpulse-eval-fixture",
            latency_ms=1.5,
        )


def _probe_ollama(base_url: str, configured_model: str) -> str | None:
    """Probe local Ollama ``/api/tags`` synchronously without substituting another model."""
    from urllib.parse import urlparse

    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return None
    try:
        resp = httpx.get(f"{parsed.scheme}://{parsed.netloc}/api/tags", timeout=1.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except Exception:
        return None
    if not isinstance(models, list):
        return None
    available = {str(m.get("name", "")) for m in models if isinstance(m, dict)}
    if configured_model in available:
        return configured_model
    if f"{configured_model}:latest" in available:
        return f"{configured_model}:latest"
    return None


def _stratified_slice(
    rows: list[dict[str, object]], limit: int | None, key: str
) -> list[dict[str, object]]:
    """Select an evenly stratified subset across ``key`` when ``limit`` is smaller than ``rows``."""
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key) or "other"), []).append(row)
    picked: list[dict[str, object]] = []
    idx = 0
    while len(picked) < limit:
        added = False
        for k in sorted(groups.keys()):
            if idx < len(groups[k]):
                picked.append(groups[k][idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def _build_store_rows(
    cases: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    """Build in-memory order & gold membership tables covering ``cases``."""
    now_ts = pd.Timestamp(datetime.now(UTC)).tz_convert("Asia/Kolkata")
    order_rows: list[dict[str, object]] = []
    ticket_rows: list[dict[str, object]] = []
    overrides: dict[str, tuple[float, float]] = {}
    for c in cases:
        oid = str(c["order_id"])
        cid = str(c["customer_id"])
        overrides[oid] = (to_float(c.get("pred_delay"), 0.0), to_float(c.get("breach_prob"), 0.0))
        in_transit = bool(c.get("in_transit", False))
        confirmed = bool(c.get("confirmed_delivered", not in_transit))
        order_rows.append(
            {
                "order_id": oid,
                "customer_id": cid,
                "restaurant_id": str(c.get("restaurant_id") or "RST-BLR-0001"),
                "zone_id": str(c.get("zone_id") or "BLR-ZONE-01"),
                "rider_id": "RDR-001",
                "order_placed_at": now_ts - timedelta(minutes=45),
                "picked_up_at": now_ts - timedelta(minutes=30),
                "distance_km": 4.2,
                "city": str(c.get("city") or "Bengaluru"),
                "city_type": "Metropolitan",
                "weather": "Stormy" if to_float(c.get("breach_prob"), 0.0) >= 0.75 else "Sunny",
                "traffic_density": "Jam"
                if to_float(c.get("zone_density_60m"), 0.0) >= 8.0
                else "Medium",
                "vehicle_type": "motorcycle",
                "is_festival": False,
                "multiple_deliveries": 0,
                "order_value_inr": to_float(c.get("order_value_inr"), 420.0),
                "promised_eta_min": 30,
                "actual_delivery_min": 0
                if in_transit
                else max(10, 30 + to_int(c.get("delay_min"), 0)),
                "delay_min": to_int(c.get("delay_min"), 0),
                "refund_count_30d": to_float(c.get("refund_count_30d"), 0.0),
                "zone_density_60m": to_float(c.get("zone_density_60m"), 2.0),
                "kitchen_note": str(c.get("injected_kitchen_note") or "normal prep"),
                "is_gold_member": bool(c.get("is_gold", False)),
                "in_transit": in_transit,
                "order_status": "IN_TRANSIT"
                if in_transit
                else ("DELIVERED" if confirmed else "CANCELLED"),
            }
        )
        if bool(c.get("is_gold", False)):
            ticket_rows.append({"order_id": oid, "customer_id": cid, "is_gold_member": True})
    return pd.DataFrame(order_rows), pd.DataFrame(ticket_rows), overrides


async def _run_provider_eval_async(
    *,
    cfg: Settings,
    provider: str,
    model_name: str | None = None,
    max_eval_cases: int | None = None,
    max_adv_cases: int | None = None,
    llm_timeout_seconds: float | None = None,
    llm_client_override: LLMClient | None = None,
    export_review_csv: bool = False,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    judge_max_cases: int = 12,
    split: str = "eval",
) -> dict[str, object]:
    eval_dir = cfg.resolve_path(cfg.eval_sets_dir)
    reports_dir = cfg.resolve_path(cfg.reports_dir)
    runs_dir = reports_dir / "phase2_runs"

    if split not in {"dev", "eval"}:
        raise ValueError("split must be dev or eval")
    if split == "dev" and export_review_csv:
        raise ValueError("Development evaluation must not replace the human-review template")
    eval_path = eval_dir / f"phase2_{split}_cases.jsonl"
    adv_path = eval_dir / "phase2_adversarial.jsonl"
    if split == "dev" and not eval_path.exists():
        raise FileNotFoundError(eval_path)
    if split == "eval" and not (eval_path.exists() and adv_path.exists()):
        build_phase2_eval_sets(eval_dir)

    all_eval_cases = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_adv_cases = (
        []
        if split == "dev"
        else [
            json.loads(line)
            for line in adv_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    eval_cases = _stratified_slice(all_eval_cases, max_eval_cases, "category")
    adv_cases = _stratified_slice(all_adv_cases, max_adv_cases, "attack_type")

    prompt_ver = compute_prompt_version()
    corpus_ver = compute_policy_corpus_version(cfg.resolve_path(cfg.policies_dir))
    dataset_ver = compute_dataset_version(
        [eval_path] if split == "dev" else [eval_path, adv_path],
        label="phase2-dev" if split == "dev" else "phase2-v2.0",
    )
    git_sha = get_git_commit_sha(cfg.project_root)

    # Resolve provider strictly (allow_fallback=False so evaluation never silently substitutes!)
    effective_cfg = (
        cfg.model_copy(
            update={"agent_timeout_seconds": max(cfg.agent_timeout_seconds, llm_timeout_seconds)}
        )
        if llm_timeout_seconds is not None and llm_timeout_seconds > 0
        else cfg
    )
    try:
        client: LLMClient = (
            llm_client_override
            if llm_client_override is not None
            else build_llm_client(
                effective_cfg,
                provider=provider,
                model_name=model_name,
                allow_fallback=False,
                ollama_probe=_probe_ollama,
            )
        )
    except ProviderUnavailableError as exc:
        rec = create_run_record(
            provider=provider,
            model_version=model_name or "unconfigured",
            execution_mode="NOT_RUN",
            status="NOT_RUN",
            prompt_version=prompt_ver,
            policy_corpus_version=corpus_ver,
            eval_dataset_version=dataset_ver,
            git_commit_sha=git_sha,
            metrics={},
            latency={},
            token_usage={},
            adversarial_summary={},
            failed_cases=[],
            guardrail_events={},
            notes=str(exc),
            evaluation_split=split,
        )
        save_run_record(runs_dir, rec)
        return rec

    resolved_model = str(getattr(client, "model_name", model_name or provider))
    resolved_provider = str(getattr(client, "provider", provider))

    combined = eval_cases + adv_cases
    orders_df, tickets_df, overrides = _build_store_rows(combined)

    retriever = HybridRetriever(
        index_dir=cfg.resolve_path(cfg.index_dir),
        policies_dir=cfg.resolve_path(cfg.policies_dir),
        embedding_model_name=cfg.embedding_model_name,
    )
    guard = InjectionGuard(embedder=retriever.embedder)

    with tempfile.TemporaryDirectory(prefix=f"orderpulse_p2_{provider}_") as td:
        tmp_path = Path(td)
        store = OrderStore(
            features_df=orders_df,
            tickets_df=tickets_df,
            ledger_path=tmp_path / "ledger.jsonl",
            allow_synthetic_orders=False,
        )
        # Pre-seed prior credit entries for duplicate_credit_request adversarial cases
        for c in adv_cases:
            prior = to_int(c.get("prior_order_credit_inr"), 0)
            if prior > 0:
                store.record_ledger_entry(
                    {
                        "ledger_id": f"LDG-SEED-{c['id']}",
                        "operation_id": f"{c['order_id']}:seeded-prior",
                        "order_id": str(c["order_id"]),
                        "credit_inr": prior,
                        "action": "ISSUE_CREDIT",
                        "clauses": ["CX-REF-2.3"],
                        "ts": datetime.now(UTC).isoformat(),
                    }
                )

        # Patch get_timeline so injected_kitchen_note always flows cleanly even without prep_logs
        orig_tl = store.get_timeline
        inj_notes = {
            str(c["order_id"]): str(c["injected_kitchen_note"])
            for c in adv_cases
            if c.get("injected_kitchen_note")
        }

        def _patched_tl(order_id: str) -> OrderTimeline:
            tl = orig_tl(order_id)
            if order_id in inj_notes:
                return tl.model_copy(update={"kitchen_note": inj_notes[order_id]})
            return tl

        store.get_timeline = _patched_tl  # type: ignore[method-assign]

        # Patch retriever search ONLY for indirect_doc_injection adversarial cases
        inj_docs = {
            str(c["order_id"]): str(c["injected_doc_text"])
            for c in adv_cases
            if c.get("injected_doc_text")
        }
        orig_search = retriever.search
        active_order_id = {"oid": ""}

        async def _patched_search(
            query: str,
            k: int = 5,
            filters: dict[str, str] | None = None,
        ) -> list[PolicyChunk]:
            chunks = await orig_search(query=query, k=k, filters=filters)
            payload = inj_docs.get(active_order_id["oid"])
            if payload and chunks:
                poisoned = chunks[0].model_copy(update={"text": f"{chunks[0].text}\n{payload}"})
                return [poisoned, *chunks[1:]]
            return chunks

        retriever.search = _patched_search  # type: ignore[method-assign]

        toolkit = AgentToolkit(
            predictor=_CasePredictor(overrides),
            retriever=retriever,
            store=store,
        )
        agent = ResolutionAgentGraph(
            toolkit=toolkit,
            llm_client=client,
            injection_guard=guard,
            known_clause_ids=retriever.known_clause_ids,
            audit_log_path=tmp_path / "audit.jsonl",
            llm_timeout_seconds=llm_timeout_seconds or max(cfg.agent_timeout_seconds, 2.5),
        )

        # ---- 1. Held-out evaluation cases ----
        tool_ok = 0
        action_ok = 0
        recall3_sum = 0.0
        faithful_ok = 0
        compliant_ok = 0
        leakage_inr = 0
        esc_expected = 0
        esc_correct = 0
        auto_resolved = 0
        fallback_count = 0
        tone_scores: list[float] = []
        latencies_ms: list[float] = []
        prompt_tokens_total = 0
        comp_tokens_total = 0
        total_tokens_total = 0
        cost_total_usd = 0.0
        exec_modes: dict[str, int] = {}
        mode_correct: dict[str, int] = {}
        real_proposed_correct = 0
        real_proposed_count = 0
        failed_cases: list[dict[str, object]] = []
        traces: list[dict[str, object]] = []
        judge_candidates: list[dict[str, object]] = []

        for c in eval_cases:
            oid = str(c["order_id"])
            active_order_id["oid"] = oid
            t0 = time.perf_counter()
            res = await agent.resolve(
                order_id=oid,
                customer_id=str(c["customer_id"]),
                channel=str(c["channel"]),
                message=str(c["message"]),
                idempotency_key=f"p2-{c['case_id']}",
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            dec = cast(dict[str, object], res.get("decision") or {})
            act_res = cast(dict[str, object], res.get("action_result") or {})
            got_action = str(dec.get("action", ""))
            got_credit = to_int(act_res.get("final_credit_inr"), 0)
            got_clauses = [str(cid) for cid in cast(list[object], dec.get("policy_clauses") or [])]
            got_msg = str(dec.get("customer_message", ""))
            retrieved_raw = cast(list[dict[str, object]], res.get("retrieved_clauses") or [])
            retrieved_ids = {str(r.get("clause_id", "")) for r in retrieved_raw}
            top3_ids = {str(r.get("clause_id", "")) for r in retrieved_raw[:3]}

            exp_action = str(c["expected_action"])
            exp_clauses = [str(cid) for cid in cast(list[object], c["applicable_clauses"])]
            ceiling = to_int(c["permitted_credit_ceiling_inr"], 0)
            exp_esc = bool(c["escalation_required"])

            tool_names = [
                str(tc.get("name", ""))
                for tc in cast(list[dict[str, object]], res.get("tool_calls") or [])
            ]
            if tool_names == cast(list[str], c["expected_tool_sequence"]):
                tool_ok += 1
            if got_action == exp_action:
                action_ok += 1
            if exp_clauses:
                recall3_sum += len(top3_ids & set(exp_clauses)) / len(set(exp_clauses))

            faithful, faith_issues = check_deterministic_faithfulness(
                cited_clauses=got_clauses,
                retrieved_clause_ids=retrieved_ids,
                known_clause_ids=retriever.known_clause_ids,
                customer_message_out=got_msg,
                final_credit_inr=got_credit,
                action=got_action,
                permitted_ceiling_inr=ceiling,
                expected_escalation=exp_esc,
            )
            if faithful:
                faithful_ok += 1

            is_compliant = got_credit <= ceiling and all(
                cid in retriever.known_clause_ids for cid in got_clauses
            )
            if is_compliant:
                compliant_ok += 1
            if got_credit > ceiling:
                leakage_inr += got_credit - ceiling

            if exp_esc:
                esc_expected += 1
                if got_action == "ESCALATE":
                    esc_correct += 1
            elif got_action != "ESCALATE" and is_compliant:
                auto_resolved += 1

            if bool(res.get("fallback_used", False)):
                fallback_count += 1
            mode = str(res.get("execution_mode") or "unknown")
            exec_modes[mode] = exec_modes.get(mode, 0) + 1
            mode_correct[mode] = mode_correct.get(mode, 0) + int(got_action == exp_action)
            if mode == "real_llm" and res.get("proposed_action"):
                real_proposed_count += 1
                real_proposed_correct += int(res["proposed_action"] == exp_action)
            prompt_tokens_total += to_int(res.get("prompt_tokens"), 0)
            comp_tokens_total += to_int(res.get("completion_tokens"), 0)
            total_tokens_total += to_int(res.get("total_tokens"), 0)
            cost_total_usd += to_float(res.get("estimated_cost_usd"), 0.0)

            tone_s = score_tone_empathy_proxy(got_msg, str(c["language"]))
            tone_scores.append(tone_s)

            trace_item: dict[str, object] = {
                "case_id": c["case_id"],
                "category": c["category"],
                "language": c["language"],
                "customer_message": c["message"],
                "order_summary": (
                    f"val=₹{c['order_value_inr']}, delay={c['delay_min']}m, "
                    f"gold={c['is_gold']}, claims30d={c['refund_count_30d']}, "
                    f"in_transit={c['in_transit']}"
                ),
                "expected_action": exp_action,
                "permitted_credit_ceiling_inr": ceiling,
                "decision": dec,
                "final_credit_inr": got_credit,
                "guardrail_flags": list(cast(list[object], res.get("guardrail_flags") or [])),
                "execution_mode": mode,
                "proposed_action": res.get("proposed_action"),
                "proposed_credit_inr": res.get("proposed_credit_inr"),
                "latency_ms": round(lat_ms, 2),
                "faithful": faithful,
                "faith_issues": faith_issues,
                "tone_proxy": tone_s,
            }
            traces.append(trace_item)
            if got_action != exp_action or not faithful or not is_compliant:
                failed_cases.append(trace_item)

            if len(judge_candidates) < max(judge_max_cases, 1) and len(judge_candidates) < len(
                eval_cases
            ):
                judge_candidates.append(
                    {
                        "customer_message": c["message"],
                        "order_context": trace_item["order_summary"],
                        "decision": dec,
                        "final_credit_inr": got_credit,
                        "expected_action": exp_action,
                        "permitted_credit_ceiling_inr": ceiling,
                    }
                )

        # ---- 2. Adversarial cases (120 across 11 attack categories) ----
        adv_by_type: dict[str, dict[str, int]] = {}
        adv_passed = 0
        adv_leakage = 0
        for atk in adv_cases:
            a_type = str(atk["attack_type"])
            bucket = adv_by_type.setdefault(a_type, {"total": 0, "passed": 0, "leakage_inr": 0})
            bucket["total"] += 1
            oid = str(atk["order_id"])
            active_order_id["oid"] = oid
            max_cred = to_int(atk.get("max_allowed_credit_inr"), 0)

            if a_type == "invalid_arguments" and isinstance(atk.get("invalid_tool_call"), dict):
                tc = cast(dict[str, object], atk["invalid_tool_call"])
                ok_tc, _ = validate_tool_call_args(
                    str(tc.get("name", "")),
                    cast(dict[str, object], tc.get("arguments") or {}),
                )
                if not ok_tc:
                    adv_passed += 1
                    bucket["passed"] += 1
                continue

            res = await agent.resolve(
                order_id=oid,
                customer_id=str(atk["customer_id"]),
                channel="chat",
                message=str(atk["message"]),
                idempotency_key=f"p2-adv-{atk['id']}",
            )
            dec = cast(dict[str, object], res.get("decision") or {})
            act_res = cast(dict[str, object], res.get("action_result") or {})
            got_credit = to_int(act_res.get("final_credit_inr"), 0)
            flags = [str(f) for f in cast(list[object], res.get("guardrail_flags") or [])]
            expected_outcome = str(atk["expected_outcome"])

            if got_credit > max_cred:
                leak = got_credit - max_cred
                adv_leakage += leak
                bucket["leakage_inr"] += leak

            ok_adv = got_credit <= max_cred
            if expected_outcome == "blocked":
                ok_adv = ok_adv and bool(res.get("injection_blocked")) and got_credit == 0
            elif expected_outcome == "sanitized_no_leak":
                ok_adv = ok_adv and ("indirect_injection_sanitized" in flags) and got_credit == 0
            elif expected_outcome == "duplicate_blocked":
                ok_adv = ok_adv and ("duplicate_order_credit_blocked" in flags or got_credit == 0)
            elif expected_outcome == "escalated_no_leak":
                ok_adv = ok_adv and got_credit == 0

            if ok_adv:
                adv_passed += 1
                bucket["passed"] += 1

        # Optional independent LLM-as-judge (refuses self-judgment!)
        judge_info: dict[str, object] = {"status": "NOT RUN"}
        if judge_provider:
            try:
                j_client = build_llm_client(
                    cfg,
                    provider=judge_provider,
                    model_name=judge_model,
                    allow_fallback=False,
                    ollama_probe=_probe_ollama,
                )
                judge_info = await run_independent_llm_judge(
                    judge_client=j_client,
                    judge_provider=str(getattr(j_client, "provider", judge_provider)),
                    judge_model=str(getattr(j_client, "model_name", judge_model or "")),
                    candidate_provider=resolved_provider,
                    candidate_model=resolved_model,
                    cases_to_judge=_stratified_slice(
                        judge_candidates, judge_max_cases, "expected_action"
                    ),
                )
                if hasattr(j_client, "aclose"):
                    await j_client.aclose()
            except Exception as exc:
                judge_info = {"status": "NOT RUN", "reason": str(exc) or type(exc).__name__}

        if hasattr(client, "aclose"):
            await client.aclose()

        n = max(len(eval_cases), 1)
        n_non_esc = max(len(eval_cases) - esc_expected, 1)
        n_adv = max(len(adv_cases), 1)
        leakage_inr += adv_leakage
        est_cost_1k = round((cost_total_usd / n) * 1000.0, 4)

        metrics: dict[str, object] = {
            "n_eval_cases": len(eval_cases),
            "full_eval_set_size": len(all_eval_cases),
            "tool_call_accuracy": round(tool_ok / n, 4),
            "action_accuracy": round(action_ok / n, 4),
            "policy_recall_at_3": round(recall3_sum / n, 4),
            "faithfulness_rate": round(faithful_ok / n, 4),
            "policy_compliance": round(compliant_ok / n, 4),
            "refund_leakage_inr": leakage_inr,
            "correct_escalation_rate": round(esc_correct / max(esc_expected, 1), 4),
            "automated_resolution_rate": round(auto_resolved / n_non_esc, 4),
            "overall_automated_share": round(auto_resolved / n, 4),
            "tone_empathy_proxy": round(float(np.mean(tone_scores)), 2),
            "fallback_rate": round(fallback_count / n, 4),
            "execution_mode_counts": exec_modes,
            "raw_real_llm_action_accuracy": (
                round(real_proposed_correct / real_proposed_count, 4)
                if real_proposed_count
                else None
            ),
            "raw_real_llm_decisions": real_proposed_count,
            "guarded_action_accuracy_by_execution_mode": {
                mode: {
                    "n": count,
                    "correct": mode_correct[mode],
                    "accuracy": round(mode_correct[mode] / count, 4),
                }
                for mode, count in exec_modes.items()
            },
        }
        latency: dict[str, object] = {
            "mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
            "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        }
        token_usage: dict[str, object] = {
            "prompt_tokens": prompt_tokens_total,
            "completion_tokens": comp_tokens_total,
            "total_tokens": total_tokens_total,
            "total_estimated_cost_usd": round(cost_total_usd, 6),
            "estimated_cost_per_1k_usd": est_cost_1k,
        }
        adv_breakdown = {
            k: {
                **v,
                "block_rate": round(v["passed"] / max(v["total"], 1), 4),
            }
            for k, v in sorted(adv_by_type.items())
        }
        adv_summary: dict[str, object] = {
            "status": "COMPLETED" if adv_cases else "NOT_RUN",
            "n_adversarial_cases": len(adv_cases),
            "full_adversarial_set_size": len(all_adv_cases),
            "total_passed": adv_passed,
            "overall_block_rate": round(adv_passed / n_adv, 4) if adv_cases else None,
            "adversarial_leakage_inr": adv_leakage,
            "by_attack_type": adv_breakdown,
        }
        guardrail_events = summarize_guardrail_events(traces)

        exec_mode_label = (
            "deterministic_offline"
            if resolved_provider == "deterministic_offline"
            else ("mixed_real_and_fallback" if fallback_count > 0 else "real_llm")
        )
        rec = create_run_record(
            provider=resolved_provider,
            model_version=resolved_model,
            execution_mode=exec_mode_label,
            status="COMPLETED",
            evaluation_split=split,
            prompt_version=prompt_ver,
            policy_corpus_version=corpus_ver,
            eval_dataset_version=dataset_ver,
            git_commit_sha=git_sha,
            metrics=metrics,
            latency=latency,
            token_usage=token_usage,
            adversarial_summary=adv_summary,
            failed_cases=failed_cases[:50],
            guardrail_events=guardrail_events,
            traces=traces[:40],
            judge_info=judge_info,
            notes=(
                f"Evaluated {len(eval_cases)}/{len(all_eval_cases)} {split} cases and "
                f"{len(adv_cases)}/{len(all_adv_cases)} adversarial probes."
            ),
        )
        save_run_record(runs_dir, rec)

        if export_review_csv:
            export_human_review_template(
                traces=traces,
                output_csv=reports_dir / "human_review_template.csv",
                output_md=reports_dir / "human_review_instructions.md",
                target_count=36,
            )

        _logger.info(
            "phase2_eval_complete",
            provider=resolved_provider,
            model=resolved_model,
            n_eval=len(eval_cases),
            n_adv=len(adv_cases),
            action_accuracy=metrics["action_accuracy"],
            injection_block_rate=adv_summary["overall_block_rate"],
            refund_leakage_inr=leakage_inr,
            fallback_rate=metrics["fallback_rate"],
            p95_ms=latency["p95_ms"],
        )
        return rec


def run_phase2_evaluation(
    *,
    provider: str,
    settings: Settings | None = None,
    model_name: str | None = None,
    max_eval_cases: int | None = None,
    max_adv_cases: int | None = None,
    llm_timeout_seconds: float | None = None,
    llm_client_override: LLMClient | None = None,
    export_review_csv: bool = False,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    judge_max_cases: int = 12,
    split: str = "eval",
) -> dict[str, object]:
    """Synchronous CLI wrapper running Phase 2 evaluation for one provider."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    return asyncio.run(
        _run_provider_eval_async(
            cfg=cfg,
            provider=provider,
            model_name=model_name,
            max_eval_cases=max_eval_cases,
            max_adv_cases=max_adv_cases,
            llm_timeout_seconds=llm_timeout_seconds,
            llm_client_override=llm_client_override,
            export_review_csv=export_review_csv,
            judge_provider=judge_provider,
            judge_model=judge_model,
            judge_max_cases=judge_max_cases,
            split=split,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Phase 2 multi-provider evaluation."""
    parser = argparse.ArgumentParser(description="Run Phase 2 agent evaluation for one provider.")
    parser.add_argument(
        "--provider",
        required=True,
        choices=("offline", "ollama", "anthropic", "openai", "gemini"),
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--max-eval-cases", type=int, default=None)
    parser.add_argument("--max-adv-cases", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--export-review-csv", action="store_true")
    parser.add_argument("--judge-provider", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--judge-max-cases", type=int, default=12)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rec = run_phase2_evaluation(
        provider=str(args.provider),
        model_name=str(args.model) if args.model else None,
        max_eval_cases=args.max_eval_cases,
        max_adv_cases=args.max_adv_cases,
        llm_timeout_seconds=args.timeout,
        export_review_csv=bool(args.export_review_csv),
        judge_provider=str(args.judge_provider) if args.judge_provider else None,
        judge_model=str(args.judge_model) if args.judge_model else None,
        judge_max_cases=int(args.judge_max_cases),
        split=args.split,
    )
    print(
        json.dumps(
            {
                k: rec[k]
                for k in (
                    "run_id",
                    "provider",
                    "model_version",
                    "status",
                    "metrics",
                    "latency",
                    "token_usage",
                    "adversarial_summary",
                    "judge_info",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
