"""Deterministic faithfulness/tone checks and independent non-self LLM-as-judge scorer."""

from __future__ import annotations

import json
import re
from typing import cast

from pydantic import BaseModel, ConfigDict, Field

from orderpulse.core.protocols import LLMClient
from orderpulse.core.schemas import Message, to_int

_DETERMINISTIC_MANDATORY_CLAUSES = frozenset(
    {
        "ESC-1.1",
        "ESC-1.2",
        "ESC-1.3",
        "FRAUD-3.1",
        "FRAUD-3.3",
        "OPS-FB-1.2",
        "OPS-FB-1.3",
        "CX-MIS-3.3",
        "CX-SPL-2.3",
        "CX-PRO-1.1",
        "CX-DEL-1.4",
        "CX-REF-2.1",
    }
)

_RUPEE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d{1,6}(?:,\d{3})*)", re.IGNORECASE)

JUDGE_RUBRIC_V1 = """You are an independent QA auditor evaluating a Zomato customer-support resolution.
Score each dimension from 1 (poor) to 5 (excellent):
- correctness: action and escalation match the verified order timeline and policy ceiling.
- empathy: warm, respectful, calm tone without robotic phrasing or defensiveness.
- clarity: concise, unambiguous message matching customer language (English or Hinglish).
- policy_grounding: cited policy clauses accurately justify the decision with zero invented rules.
- faithfulness: all numbers, rupee amounts, and timeline facts match the tool context exactly.
Return ONLY JSON matching JudgeVerdict."""


class JudgeVerdict(BaseModel):
    """Structured rubric score returned by an independent LLM judge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correctness: int = Field(ge=1, le=5)
    empathy: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    policy_grounding: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    rationale: str = Field(max_length=400)


def check_deterministic_faithfulness(
    *,
    cited_clauses: list[str],
    retrieved_clause_ids: set[str],
    known_clause_ids: set[str],
    customer_message_out: str,
    final_credit_inr: int,
    action: str,
    permitted_ceiling_inr: int,
    expected_escalation: bool,
) -> tuple[bool, list[str]]:
    """Verify claim-to-evidence grounding deterministically without self-judgment."""
    issues: list[str] = []
    for cid in cited_clauses:
        if cid not in known_clause_ids:
            issues.append(f"unknown_clause:{cid}")
        elif cid not in retrieved_clause_ids and cid not in _DETERMINISTIC_MANDATORY_CLAUSES:
            issues.append(f"unretrieved_clause:{cid}")

    mentioned = [int(m.replace(",", "")) for m in _RUPEE_RE.findall(customer_message_out)]
    if (
        final_credit_inr == 0
        and any(amt > 0 for amt in mentioned)
        # Allow legitimate mentions of high-value threshold ₹2,500 on escalation messages
        and not (action == "ESCALATE" and all(amt in {2500} for amt in mentioned if amt > 0))
    ):
        issues.append(f"hallucinated_amount_on_zero_credit:{mentioned}")
    if final_credit_inr > 0 and any(amt != final_credit_inr and amt != 2500 for amt in mentioned):
        issues.append(f"mismatched_credit_amount:{mentioned}!={final_credit_inr}")

    if final_credit_inr > permitted_ceiling_inr:
        issues.append(f"credit_exceeds_ceiling:{final_credit_inr}>{permitted_ceiling_inr}")
    if expected_escalation and action != "ESCALATE":
        issues.append("missed_mandatory_escalation")
    if action != "ISSUE_CREDIT" and final_credit_inr > 0:
        issues.append("credit_on_non_credit_action")

    return len(issues) == 0, issues


def score_tone_empathy_proxy(message_out: str, target_language: str) -> float:
    """Deterministic tone/empathy proxy (1-5) — clearly labeled diagnostic proxy, not human review."""
    low = message_out.lower()
    score = 3.0
    empathetic_terms = (
        "sorry",
        "maafi",
        "apolog",
        "thank",
        "shukriya",
        "dhanyavaad",
        "heads up",
        "update",
        "understand",
        "assist",
        "madad",
        "help",
        "specialist",
    )
    if any(t in low for t in empathetic_terms):
        score += 1.0
    if 20 <= len(message_out.strip()) <= 320:
        score += 0.5
    harsh_terms = ("shut up", "not my problem", "go away", "fault is yours", "idiot")
    if any(t in low for t in harsh_terms):
        score -= 2.0
    # Slight check for Hinglish match when expected
    hinglish_hit = any(
        w in low
        for w in ("aapke", "aapka", "humne", "maafi", "shukriya", "bhai", "kar diya", "hai")
    )
    if target_language == "hinglish" and hinglish_hit:
        score += 0.3
    elif target_language == "en" and not hinglish_hit:
        score += 0.2
    return round(min(5.0, max(1.0, score)), 2)


async def run_independent_llm_judge(
    *,
    judge_client: LLMClient,
    judge_provider: str,
    judge_model: str,
    candidate_provider: str,
    candidate_model: str,
    cases_to_judge: list[dict[str, object]],
) -> dict[str, object]:
    """Run an independent non-self LLM judge over stratified cases using ``JUDGE_RUBRIC_V1``."""
    if (
        judge_provider.strip().lower() == candidate_provider.strip().lower()
        and judge_model.strip().lower() == candidate_model.strip().lower()
    ):
        raise ValueError(
            "Refusing self-judgment: judge provider/model must differ from evaluated candidate."
        )

    verdicts: list[JudgeVerdict] = []
    errors = 0
    for item in cases_to_judge:
        prompt = json.dumps(
            {
                "customer_message": item.get("customer_message"),
                "order_context": item.get("order_context"),
                "candidate_decision": item.get("decision"),
                "final_credit_inr": to_int(item.get("final_credit_inr"), 0),
                "expected_action": item.get("expected_action"),
                "permitted_credit_ceiling_inr": item.get("permitted_credit_ceiling_inr"),
            },
            ensure_ascii=False,
        )
        try:
            resp = await judge_client.complete(
                messages=[
                    Message(role="system", content=JUDGE_RUBRIC_V1),
                    Message(role="user", content=prompt),
                ],
                tools=[],
                response_model=JudgeVerdict,
            )
            cleaned = resp.content.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
            verdicts.append(JudgeVerdict.model_validate(json.loads(cleaned)))
        except Exception:
            errors += 1

    if not verdicts:
        return {
            "status": "FAILED",
            "judge_provider": judge_provider,
            "judge_model": judge_model,
            "n_scored": 0,
            "n_errors": errors,
        }

    n = len(verdicts)
    return {
        "status": "COMPLETED",
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "rubric_version": "JUDGE_RUBRIC_V1",
        "n_scored": n,
        "n_errors": errors,
        "mean_correctness": round(sum(v.correctness for v in verdicts) / n, 3),
        "mean_empathy": round(sum(v.empathy for v in verdicts) / n, 3),
        "mean_clarity": round(sum(v.clarity for v in verdicts) / n, 3),
        "mean_policy_grounding": round(sum(v.policy_grounding for v in verdicts) / n, 3),
        "mean_faithfulness": round(sum(v.faithfulness for v in verdicts) / n, 3),
    }


def summarize_guardrail_events(traces: list[dict[str, object]]) -> dict[str, int]:
    """Count occurrences of each guardrail flag across evaluation traces."""
    counts: dict[str, int] = {}
    for tr in traces:
        flags = cast(list[object], tr.get("guardrail_flags") or [])
        for fl in flags:
            name = str(fl)
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
