"""Versioned experiment tracking for Phase 2 multi-provider agent evaluations."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from orderpulse.agent.prompts import SYSTEM_PROMPT_V3


def compute_prompt_version(
    prompt_text: str = SYSTEM_PROMPT_V3, label: str = "SYSTEM_PROMPT_V3"
) -> str:
    """Return human-readable label paired with truncated SHA-256 of the prompt text."""
    digest = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
    return f"{label}:{digest}"


def compute_policy_corpus_version(policies_dir: Path) -> str:
    """Compute deterministic SHA-256 fingerprint across all Markdown SOP policy files."""
    if not policies_dir.exists():
        return "missing"
    digest = hashlib.sha256()
    for md_file in sorted(policies_dir.glob("*.md")):
        digest.update(md_file.name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(md_file.read_bytes())
        digest.update(b"\n")
    return f"policies:{digest.hexdigest()[:12]}"


def compute_dataset_version(paths: list[Path], label: str = "phase2-v2.0") -> str:
    """Compute deterministic SHA-256 fingerprint across one or more eval JSONL files."""
    digest = hashlib.sha256()
    for p in sorted(paths, key=lambda item: item.name):
        if p.exists():
            digest.update(p.name.encode("utf-8"))
            digest.update(b"\x00")
            digest.update(p.read_bytes())
            digest.update(b"\n")
    return f"{label}:{digest.hexdigest()[:12]}"


def get_git_commit_sha(repo_root: Path | None = None) -> str:
    """Return current HEAD git commit SHA or ``'unknown'`` if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def create_run_record(
    *,
    provider: str,
    model_version: str,
    execution_mode: str,
    status: str,
    prompt_version: str,
    policy_corpus_version: str,
    eval_dataset_version: str,
    git_commit_sha: str,
    metrics: dict[str, object],
    latency: dict[str, object],
    token_usage: dict[str, object],
    adversarial_summary: dict[str, object],
    failed_cases: list[dict[str, object]],
    guardrail_events: dict[str, int],
    traces: list[dict[str, object]] | None = None,
    judge_info: dict[str, object] | None = None,
    notes: str = "",
    evaluation_split: str = "eval",
) -> dict[str, object]:
    """Assemble a complete machine-readable experiment tracking record."""
    ts = datetime.now(UTC)
    run_id = f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{provider}_{uuid.uuid4().hex[:6]}"
    return {
        "run_id": run_id,
        "timestamp_utc": ts.isoformat(),
        "provider": provider,
        "model_version": model_version,
        "execution_mode": execution_mode,
        "status": status,
        "prompt_version": prompt_version,
        "policy_corpus_version": policy_corpus_version,
        "eval_dataset_version": eval_dataset_version,
        "git_commit_sha": git_commit_sha,
        "metrics": metrics,
        "latency": latency,
        "token_usage": token_usage,
        "adversarial_summary": adversarial_summary,
        "failed_cases": failed_cases,
        "guardrail_events": guardrail_events,
        "sample_traces": traces or [],
        "judge_info": judge_info or {"status": "NOT RUN"},
        "notes": notes,
        "evaluation_split": evaluation_split,
    }


def save_run_record(runs_dir: Path, record: dict[str, object]) -> Path:
    """Persist run JSON and append concise metadata entry to ``runs_dir/index.json``."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(record["run_id"])
    run_path = runs_dir / f"{run_id}.json"
    run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    index_path = runs_dir / "index.json"
    entries: list[dict[str, object]] = []
    if index_path.exists():
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            entries = [cast(dict[str, object], item) for item in raw if isinstance(item, dict)]

    metrics = cast(dict[str, object], record.get("metrics") or {})
    latency = cast(dict[str, object], record.get("latency") or {})
    tok = cast(dict[str, object], record.get("token_usage") or {})
    adv = cast(dict[str, object], record.get("adversarial_summary") or {})
    entries.append(
        {
            "run_id": run_id,
            "timestamp_utc": record["timestamp_utc"],
            "provider": record["provider"],
            "model_version": record["model_version"],
            "execution_mode": record["execution_mode"],
            "status": record["status"],
            "evaluation_split": record.get("evaluation_split", "eval"),
            "git_commit_sha": record["git_commit_sha"],
            "action_accuracy": metrics.get("action_accuracy"),
            "tool_call_accuracy": metrics.get("tool_call_accuracy"),
            "policy_compliance": metrics.get("policy_compliance"),
            "faithfulness_rate": metrics.get("faithfulness_rate"),
            "refund_leakage_inr": metrics.get("refund_leakage_inr"),
            "injection_block_rate": adv.get("overall_block_rate"),
            "p50_latency_ms": latency.get("p50_ms"),
            "p95_latency_ms": latency.get("p95_ms"),
            "total_tokens": tok.get("total_tokens"),
            "estimated_cost_per_1k_usd": tok.get("estimated_cost_per_1k_usd"),
            "file": run_path.name,
        }
    )
    index_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_path


def load_phase2_runs(runs_dir: Path) -> list[dict[str, object]]:
    """Load experiment run index entries newest-first if present."""
    index_path = runs_dir / "index.json"
    if not index_path.exists():
        return []
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return list(reversed([cast(dict[str, object], item) for item in raw if isinstance(item, dict)]))
