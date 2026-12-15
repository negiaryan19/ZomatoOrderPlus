"""Tests for core decorators, logging PII masking, and Pydantic schemas."""

import asyncio
import inspect

import httpx
import pytest
from pydantic import ValidationError

from orderpulse.core.decorators import async_retry_with_backoff, log_execution_latency, ttl_cache
from orderpulse.core.logging import get_trace_id, mask_pii, set_trace_id
from orderpulse.core.schemas import ResolutionDecision


@pytest.mark.asyncio
async def test_async_retry_with_backoff_recovers_and_preserves_signature() -> None:
    """Retry transient HTTP errors and preserve functools.wraps metadata."""
    attempts = 0

    @async_retry_with_backoff(max_attempts=3, base_delay=0.01, jitter=False)
    async def flaky_call(x: int) -> int:
        """Flaky docstring."""
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise httpx.HTTPError("transient")
        return x * 2

    assert flaky_call.__name__ == "flaky_call"
    assert flaky_call.__doc__ == "Flaky docstring."
    assert list(inspect.signature(flaky_call).parameters.keys()) == ["x"]
    assert await flaky_call(21) == 42
    assert attempts == 3


@pytest.mark.asyncio
async def test_async_retry_exhausted_raises() -> None:
    """Raise original error when all retry attempts are exhausted."""

    @async_retry_with_backoff(max_attempts=2, base_delay=0.005, jitter=False)
    async def always_fails() -> None:
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        await always_fails()


@pytest.mark.asyncio
async def test_log_execution_latency_sync_and_async() -> None:
    """Verify sync and async latency decorators execute and return original values."""

    @log_execution_latency
    def sync_add(a: int, b: int) -> int:
        return a + b

    @log_execution_latency
    async def async_mul(a: int, b: int) -> int:
        await asyncio.sleep(0.001)
        return a * b

    assert sync_add(2, 3) == 5
    assert await async_mul(3, 4) == 12


@pytest.mark.asyncio
async def test_ttl_cache_hits_and_expires() -> None:
    """Verify TTL cache returns cached result before expiry and recomputes after."""
    calls = 0

    @ttl_cache(ttl_seconds=0.05)
    async def compute(q: str) -> str:
        nonlocal calls
        calls += 1
        return f"{q}:{calls}"

    first = await compute("gold")
    second = await compute("gold")
    assert first == second == "gold:1"

    await asyncio.sleep(0.06)
    third = await compute("gold")
    assert third == "gold:2"


def test_mask_pii_and_trace_id() -> None:
    """Mask Indian phone numbers and email addresses cleanly."""
    set_trace_id("tr_test123")
    assert get_trace_id() == "tr_test123"
    masked = mask_pii("Call me at +91 9876543210 or priya.sharma@example.com ASAP")
    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked
    assert "9876543210" not in masked
    assert "priya.sharma@example.com" not in masked


def test_resolution_decision_validation() -> None:
    """Enforce strict Pydantic bounds, extra='forbid', and clause regex."""
    valid = ResolutionDecision(
        action="ISSUE_CREDIT",
        credit_inr=150,
        policy_clauses=["CX-REF-2.3", "GOLD-1.4"],
        customer_message="Priya, sorry! Aapka order late tha, humne ₹150 wallet credit add kiya hai.",
        language="hinglish",
        reasoning_summary="Delay > 15m verified; Gold cap respected.",
    )
    assert valid.credit_inr == 150

    with pytest.raises(ValidationError):
        ResolutionDecision(
            action="ISSUE_CREDIT",
            credit_inr=600,
            policy_clauses=["CX-REF-2.3"],
            customer_message="Sorry for delay, adding credit to wallet right now.",
            language="en",
            reasoning_summary="Over max limit.",
        )

    with pytest.raises(ValidationError):
        ResolutionDecision(
            action="ISSUE_CREDIT",
            credit_inr=100,
            policy_clauses=["INVALID_CLAUSE"],
            customer_message="Sorry for delay, adding credit to wallet right now.",
            language="en",
            reasoning_summary="Bad clause ID.",
        )
