"""Clause-level Markdown SOP parser for Zomato policy documents."""

import hashlib
import re
from pathlib import Path

import pandas as pd

_CLAUSE_HEADER_RE = re.compile(r"^##\s+([A-Z]+-[A-Z]*-?\d+(?:\.\d+)?)\s+(.+)$")
_SECTION_HEADER_RE = re.compile(r"^section:\s*([a-z_]+)\s*$", re.IGNORECASE)
_MAX_CREDIT_RE = re.compile(r"^max_credit_inr:\s*(\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


def _infer_section(clause_id: str, file_section: str | None) -> str:
    """Infer canonical policy section from file metadata or clause prefix."""
    if file_section:
        return file_section.lower()
    if clause_id.startswith("GOLD"):
        return "gold"
    if clause_id.startswith("FRAUD"):
        return "fraud"
    if clause_id.startswith(("CX-COLD", "CX-SPL")):
        return "cold_food"
    if clause_id.startswith(("CX-REF", "CX-MIS")):
        return "refund"
    if clause_id.startswith(("ESC", "OPS-FB")):
        return "escalation"
    return "delay"


def _append_clause(
    rows: list[dict[str, object]],
    clause_id: str | None,
    title: str,
    lines: list[str],
    file_section: str | None,
    max_credit: float | None,
) -> None:
    """Append a parsed policy clause dictionary to ``rows`` if ``clause_id`` is present."""
    if clause_id is None:
        return
    body = " ".join(part.strip() for part in lines if part.strip())
    full_text = f"{clause_id} {title}: {body}".strip()
    rows.append(
        {
            "clause_id": clause_id,
            "section": _infer_section(clause_id, file_section),
            "text": full_text,
            "max_credit_inr": max_credit,
        }
    )


def capture_policy_corpus(policies_dir: Path) -> tuple[pd.DataFrame, str]:
    """Read and parse all Markdown SOP files once, returning ``(clauses_df, corpus_sha256)``."""
    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No policy markdown files found in {policies_dir}")

    hasher = hashlib.sha256()
    rows: list[dict[str, object]] = []
    for path in md_files:
        raw_bytes = path.read_bytes()
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(raw_bytes)
        hasher.update(b"\x00")

        lines = raw_bytes.decode("utf-8").splitlines()
        file_section: str | None = None
        current_id: str | None = None
        current_title: str = ""
        current_lines: list[str] = []
        current_cap: float | None = None

        for raw_line in lines:
            stripped = raw_line.strip()
            sec_match = _SECTION_HEADER_RE.match(stripped)
            if sec_match and current_id is None:
                file_section = sec_match.group(1)
                continue

            hdr_match = _CLAUSE_HEADER_RE.match(stripped)
            if hdr_match:
                _append_clause(
                    rows, current_id, current_title, current_lines, file_section, current_cap
                )
                current_id = hdr_match.group(1)
                current_title = hdr_match.group(2).strip()
                current_lines = []
                current_cap = None
                continue

            if current_id is not None:
                cap_match = _MAX_CREDIT_RE.match(stripped)
                if cap_match:
                    current_cap = float(cap_match.group(1))
                elif stripped:
                    current_lines.append(stripped)

        _append_clause(rows, current_id, current_title, current_lines, file_section, current_cap)

    df = pd.DataFrame(rows)
    df["clause_id"] = df["clause_id"].astype("string")
    df["section"] = df["section"].astype("category")
    df["text"] = df["text"].astype("string")
    df["max_credit_inr"] = pd.to_numeric(df["max_credit_inr"], errors="coerce").astype("float32")
    return df, hasher.hexdigest()


def parse_policy_corpus(policies_dir: Path) -> pd.DataFrame:
    """Parse all Markdown SOP files in ``policies_dir`` into one row per clause.

    Args:
        policies_dir: Directory containing ``*.md`` policy SOP files.

    Returns:
        DataFrame with columns ``clause_id``, ``section``, ``text``, and
        nullable ``max_credit_inr`` (``float32``).

    Raises:
        FileNotFoundError: If ``policies_dir`` contains no Markdown files.
    """
    df, _ = capture_policy_corpus(policies_dir)
    return df
