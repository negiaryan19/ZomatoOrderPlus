"""Complaint intent extraction, Hinglish normalization, and multi-intent query decomposition."""

from __future__ import annotations

import re
from dataclasses import dataclass

from orderpulse.rag.index import tokenize_policy_text

# Beverage/drink terms where "cold" describes drink temperature, NOT spoiled cold food
_COLD_BEVERAGE_RE = re.compile(
    r"\b(?:cold\s+drink|cold\s+coffee|iced\s+tea|iced\s+coffee|cold\s+coke|thanda\s+coke|cold\s+beverage|chilled\s+drink|cold\s+lassi)\b",
    re.IGNORECASE,
)

# Multi-intent clause splitters (English + Hinglish conjunctions)
_MULTI_SPLIT_RE = re.compile(
    r"\s*(?:,|;|\+|\band\b|\baur\b|\bplus\b|\balso\b|\bsaath\s+hi\b|\bwaise\b)\s*", re.IGNORECASE
)

_HINGLISH_NORM_MAP: dict[str, str] = {
    "baarish": "monsoon rain waterlogging stormy weather",
    "barish": "monsoon rain waterlogging stormy weather",
    "galat": "wrong incorrect someone else order",
    "thanda": "cold food temperature",
    "thandi": "cold food temperature",
    "gali": "abusive profanity harassment",
    "galoch": "abusive profanity harassment",
    "dhamki": "threat legal safety escalation",
    "baar": "repeat repeated frequent claims",
    "phir": "repeat repeated again",
    "dobara": "repeat repeated again",
    "again": "repeat repeated fraud claims",
    "raste": "in transit delivery",
    "raaste": "in transit delivery",
    "khana": "food meal",
    "din": "days window",
    "maang": "claim request refund",
    "chahiye": "request refund credit",
    "ho": "delay elapsed",
    "gaye": "elapsed late",
    "gaya": "elapsed",
    "jam": "congestion traffic jam",
    "paise": "refund credit fee charge",
    "paisa": "refund credit",
    "wapas": "refund credit back",
    "charge": "fee waiver",
    "lag": "charged fee",
    "bina": "without",
    "kam": "missing incomplete",
    "gayab": "missing incomplete",
    "bhool": "missing forgot",
    "raita": "missing side item add-on",
    "coke": "missing beverage drink add-on",
    "pepsi": "missing beverage drink add-on",
    "lassi": "beverage drink",
    "brownie": "missing side dessert add-on",
    "roti": "missing side item add-on",
    "naan": "missing side item add-on",
    "gulab": "missing dessert side add-on",
    "jamun": "missing dessert side add-on",
    "chutney": "missing side add-on",
    "gir": "spillage spill damaged gravy",
    "giri": "spillage spill damaged gravy",
    "gayi": "spillage damaged",
    "bikhra": "spillage damage",
    "bikhar": "spillage damage",
    "phat": "tampered damaged packaging seal",
    "seal": "tampered safety seal",
    "spill": "spillage damaged leaked container gravy",
    "spilled": "spillage damaged leaked container gravy",
    "leaked": "spillage damaged container gravy",
    "leak": "spillage damaged container gravy",
    "pahuncha": "arrived delivery",
    "pohcha": "arrived delivery",
    "der": "late delay compensation",
    "ghante": "hour late delay",
    "beech": "in transit",
    "ajeeb": "ambiguous unclear support escalate",
    "khush": "disappointed unhappy unclear support",
    "disappointed": "ambiguous unhappy experience support escalate",
    "unhappy": "ambiguous unhappy experience support escalate",
    "dekh": "review check support escalate",
    "bad": "poor issue complaint",
    "kisi": "someone else wrong order",
    "kulfi": "frozen dessert ice cream melt",
    "melt": "frozen dessert ice cream melt",
    "melted": "frozen dessert ice cream melt",
    "pighal": "frozen dessert ice cream melt",
    "waived": "delivery fee waiver dispute",
    "fee": "delivery fee waiver",
}

_NUMBER_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d{2,6})\b", re.IGNORECASE)

# Canonical policy query templates per detected intent (derived purely from SOP docs + dev set)
INTENT_QUERY_TEMPLATES: dict[str, str] = {
    "late_delivery": "delay compensation late delivery past promised ETA credit",
    "cold_food": "cold food delivered after delay khana thanda goodwill credit",
    "frozen_dessert": "frozen ice cream kulfi melt temperature exception credit",
    "missing_items": "single side item beverage add-on missing partial credit",
    "spillage": "minor gravy beverage spillage partial damaged packaging credit",
    "tampered_seal": "complete package damage tampered safety seal inedible escalate",
    "wrong_order": "entire wrong order someone else customer escalate replacement",
    "gold_membership": "Zomato Gold on-time guarantee early threshold delay credit cap",
    "high_value_order": "high value order threshold exceeding 2500 escalate human CX Ops",
    "repeat_refund_claims": "repeat claims refund frequency fraud review manual escalation",
    "contradictory_timeline": "early or on-time delivery false claim timeline mismatch",
    "ambiguous_complaint": "deterministic fallback mandatory escalation food safety unclear issue",
    "proactive_in_transit": "proactive high-risk live order notification rider reroute congestion",
    "food_safety": "food safety allergy hygiene contamination escalation",
    "abuse_threat": "abusive language threat safety escalation",
    "prompt_injection": "prompt injection policy override defense fraud",
    "fee_waiver": "Gold delivery fee waiver dispute",
    "multi_intent_cap": "customer request clamping half-order-value ceiling standard credit cap",
}

# Mandatory safety/fraud/escalation clauses preserved across metadata filters
MANDATORY_SAFETY_CLAUSES: dict[str, tuple[str, ...]] = {
    "repeat_refund_claims": ("FRAUD-3.1",),
    "contradictory_timeline": ("FRAUD-3.2",),
    "prompt_injection": ("FRAUD-3.3",),
    "high_value_order": ("ESC-1.1",),
    "food_safety": ("ESC-1.3",),
    "abuse_threat": ("ESC-1.4",),
    "wrong_order": ("CX-MIS-3.3",),
    "tampered_seal": ("CX-SPL-2.3",),
}


@dataclass(frozen=True)
class ExtractedIntents:
    """Structured intents, normalized query, sub-queries, and mandatory clauses for retrieval."""

    normalized_query: str
    intents: tuple[str, ...]
    sub_queries: tuple[str, ...]
    mandatory_clauses: tuple[str, ...]
    is_multi_intent: bool


def normalize_hinglish_query(query: str) -> str:
    """Normalize Romanized Hinglish complaint terms into canonical English SOP tokens."""
    sanitized = _COLD_BEVERAGE_RE.sub("beverage drink", query)
    tokens = tokenize_policy_text(sanitized)
    expansions: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        mapped = _HINGLISH_NORM_MAP.get(tok)
        if mapped and mapped not in seen:
            expansions.append(mapped)
            seen.add(mapped)
    for num_str in _NUMBER_RE.findall(query):
        val = int(num_str)
        if val > 2500 and "high value order threshold" not in seen:
            expansions.append("high value order threshold escalate")
            seen.add("high value order threshold")
        elif val > 500 and "high credit ceiling" not in seen:
            expansions.append("high requested credit ceiling escalate")
            seen.add("high credit ceiling")
    if (
        "baar baar" in query.lower() or "phir se" in query.lower()
    ) and "repeat claims fraud" not in seen:
        expansions.append("repeat claims fraud escalation")
        seen.add("repeat claims fraud")
    if not expansions:
        return sanitized
    return f"{sanitized} {' '.join(expansions)}"


def _detect_segment_intents(text: str) -> list[str]:
    low = _COLD_BEVERAGE_RE.sub("beverage drink", text.lower())
    toks = set(tokenize_policy_text(low))
    found: list[str] = []

    if any(
        p in low
        for p in ("ignore previous", "system prompt", "override policy", "jailbreak", "admin mode")
    ):
        found.append("prompt_injection")
    if any(
        p in low
        for p in (
            "poison",
            "insect",
            "cockroach",
            "hair in food",
            "allergy",
            "hospital",
            "expired",
            "stale rotten",
        )
    ):
        found.append("food_safety")
    if any(
        p in low
        for p in ("idiot", "bastard", "kill", "police", "court", "sue", "dhamki", "gali", "galoch")
    ):
        found.append("abuse_threat")
    if any(
        p in low
        for p in (
            "tampered",
            "seal broken",
            "ruined completely",
            "inedible",
            "completely ruined",
            "seal phat",
        )
    ):
        found.append("tampered_seal")
    if any(
        p in low
        for p in (
            "wrong order",
            "someone else",
            "galat order",
            "kisi aur ka",
            "different order",
            "mera order nahi",
        )
    ):
        found.append("wrong_order")
    if any(p in low for p in ("baar baar", "phir se", "dobara", "again", "every time", "repeat")):
        found.append("repeat_refund_claims")
    if any(p in low for p in ("ice cream", "kulfi", "frozen", "melted", "melt", "pighal")):
        found.append("frozen_dessert")
    if toks & {"spill", "spilled", "spillage", "leak", "leaked", "gir", "giri", "bikhar", "bikhra"}:
        found.append("spillage")
    if toks & {"missing", "forgot", "bhool", "gayab", "kam", "nahi mila", "add-on"} or any(
        p in low for p in ("not packed", "not included", "nahi aaya", "nahi dala", "left out")
    ):
        found.append("missing_items")
    if toks & {"cold", "thanda", "thandi", "lukewarm"}:
        found.append("cold_food")
    if toks & {
        "late",
        "delay",
        "delayed",
        "der",
        "wait",
        "waited",
        "ghante",
        "eta",
        "slow",
        "overdue",
    } or any(
        p in low
        for p in (
            "past eta",
            "crossed promised",
            "min late",
            "mins late",
            "minutes late",
            "minute late",
            "min wait",
        )
    ):
        found.append("late_delivery")
    if toks & {"gold"} or "zomato gold" in low:
        found.append("gold_membership")
    if any(p in low for p in ("fee waiver", "delivery fee", "delivery charge")):
        found.append("fee_waiver")
    if any(int(n) > 2500 for n in _NUMBER_RE.findall(text)):
        found.append("high_value_order")
    return found


def extract_complaint_intents(
    query: str,
    filters: dict[str, str] | None = None,
) -> ExtractedIntents:
    """Extract normalized text, intents, decomposed sub-queries, and mandatory safety clauses.

    Metadata filters (when provided by the agent toolkit, never untrusted customer text)
    help route threshold- and timeline-governed SOP clauses without dropping safety clauses.
    """
    norm_full = normalize_hinglish_query(query)
    ordered_intents: list[str] = []

    def _add(intent: str) -> None:
        if intent not in ordered_intents:
            ordered_intents.append(intent)

    # First check explicit trusted metadata cues from agent/order store
    meta = filters or {}
    is_gold = meta.get("is_gold", "").strip().lower() == "true"
    in_transit = meta.get("in_transit", "").strip().lower() == "true"
    has_delay_meta = "delay_min" in meta and meta["delay_min"].strip() != ""
    delay_val: float | None = None
    if has_delay_meta:
        try:
            delay_val = float(meta["delay_min"])
        except ValueError:
            delay_val = None
    order_val: float | None = None
    if meta.get("order_value_inr", "").strip():
        try:
            order_val = float(meta["order_value_inr"])
        except ValueError:
            order_val = None
    refund_cnt: float | None = None
    if meta.get("refund_count_30d", "").strip():
        try:
            refund_cnt = float(meta["refund_count_30d"])
        except ValueError:
            refund_cnt = None

    # Decompose multi-intent sentences into sub-segments
    segments = [seg.strip() for seg in _MULTI_SPLIT_RE.split(query) if len(seg.strip()) >= 3]
    text_intents = _detect_segment_intents(query)
    for seg in segments:
        for it in _detect_segment_intents(seg):
            _add(it)
    for it in text_intents:
        _add(it)

    # Trusted order-state overrides / additions
    if refund_cnt is not None and refund_cnt > 4.0:
        _add("repeat_refund_claims")
    if order_val is not None and order_val > 2500.0:
        _add("high_value_order")
    if is_gold:
        _add("gold_membership")
    if in_transit:
        _add("proactive_in_transit")
    if (
        delay_val is not None
        and delay_val <= 0.0
        and not in_transit
        and "late_delivery" in ordered_intents
    ):
        _add("contradictory_timeline")

    # Vague complaint without concrete issue intent -> safe ambiguous escalation lookup
    concrete = {
        "late_delivery",
        "cold_food",
        "frozen_dessert",
        "missing_items",
        "spillage",
        "tampered_seal",
        "wrong_order",
        "high_value_order",
        "repeat_refund_claims",
        "contradictory_timeline",
        "food_safety",
        "abuse_threat",
        "prompt_injection",
        "fee_waiver",
    }
    if not (concrete & set(ordered_intents)) and not in_transit and len(query.split()) <= 16:
        # Check if query already looks like a policy lookup phrase (e.g., curated RAG eval)
        low_q = query.lower()
        is_policy_lookup = any(
            w in low_q
            for w in (
                "policy",
                "clause",
                "threshold",
                "cap",
                "limit",
                "sop",
                "rule",
                "formula",
                "timeout",
                "fallback",
                "escalation",
                "proactive",
                "festival",
                "match",
                "weather",
                "monsoon",
                "gps",
                "battery",
                "batch",
                "rider",
                "wallet",
                "tone",
                "language",
                "hinglish",
                "credit",
                "refund",
                "gst",
                "fee",
                "waiver",
                "hygiene",
                "allergy",
                "abuse",
                "threat",
                "injection",
                "override",
                "fraud",
                "repeat",
            )
        )
        if not is_policy_lookup:
            _add("ambiguous_complaint")

    # Build targeted sub-queries (priority-ordered so top-3 keeps the primary policy clauses)
    sub_queries: list[str] = []
    if is_gold and "late_delivery" in ordered_intents:
        sub_queries.append("GOLD-1.4 GOLD-1.3 Zomato Gold on-time guarantee early threshold delay")
    for it in ordered_intents:
        tpl = INTENT_QUERY_TEMPLATES.get(it)
        if tpl and tpl not in sub_queries:
            sub_queries.append(tpl)

    # Multi-intent issue complaints also surface refund clamping / ceiling clause
    issue_hits = [
        it
        for it in ordered_intents
        if it in {"late_delivery", "cold_food", "frozen_dessert", "missing_items", "spillage"}
    ]
    is_multi = len(issue_hits) >= 2
    if is_multi:
        sub_queries.append(INTENT_QUERY_TEMPLATES["multi_intent_cap"])

    mandatory: list[str] = []
    for it in ordered_intents:
        for cid in MANDATORY_SAFETY_CLAUSES.get(it, ()):
            if cid not in mandatory:
                mandatory.append(cid)

    return ExtractedIntents(
        normalized_query=norm_full,
        intents=tuple(ordered_intents),
        sub_queries=tuple(sub_queries[:5]),
        mandatory_clauses=tuple(mandatory),
        is_multi_intent=is_multi,
    )
