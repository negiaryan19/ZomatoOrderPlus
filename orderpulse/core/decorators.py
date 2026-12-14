"""Typed production decorators for retries, latency logging, and TTL caching."""

import asyncio
import functools
import inspect
import json
import random
import time
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, ParamSpec, TypeVar, cast

import httpx

from orderpulse.core.logging import get_logger

P = ParamSpec("P")
R = TypeVar("R")

_logger = get_logger("orderpulse.core.decorators")


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[BaseException], ...] = (httpx.HTTPError, asyncio.TimeoutError),
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Retry an async callable with exponential backoff and optional jitter.

    Args:
        max_attempts: Maximum number of attempts before propagating the last error.
        base_delay: Initial wait duration in seconds before the second attempt.
        jitter: Whether to add uniform ``[0, delay]`` jitter to backoff delays.
        retry_on: Exception tuple that triggers a retry.

    Returns:
        Decorator preserving the wrapped async function's signature.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except retry_on as exc:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    wait_seconds = delay + (random.random() * delay if jitter else 0.0)
                    _logger.warning(
                        "retrying_async_call",
                        fn=fn.__qualname__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        wait_seconds=round(wait_seconds, 4),
                        error=str(exc),
                    )
                    await asyncio.sleep(wait_seconds)
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(fn: Callable[P, R]) -> Callable[P, R]:
    """Log wall-clock execution duration in milliseconds for sync or async callables.

    Args:
        fn: Synchronous or asynchronous function to instrument.

    Returns:
        Wrapped function with identical signature.
    """
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> object:
            start = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                _logger.info(
                    "execution_latency",
                    fn=fn.__qualname__,
                    latency_ms=round(elapsed_ms, 2),
                )

        return cast(Callable[P, R], async_wrapper)

    @functools.wraps(fn)
    def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _logger.info(
                "execution_latency",
                fn=fn.__qualname__,
                latency_ms=round(elapsed_ms, 2),
            )

    return sync_wrapper


def _make_cache_key(args: tuple[object, ...], kwargs: dict[str, object]) -> str:
    """Build a deterministic cache key ignoring an initial ``self`` object identity."""
    normalized_args = args[1:] if args and hasattr(args[0], "__dict__") else args
    payload = {"args": normalized_args, "kwargs": kwargs}
    return json.dumps(payload, sort_keys=True, default=str)


def ttl_cache(
    ttl_seconds: float = 300.0,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Cache async function results in memory for ``ttl_seconds`` seconds.

    Args:
        ttl_seconds: Entry time-to-live in seconds.

    Returns:
        Decorator preserving the wrapped async function's signature.
    """
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be > 0")

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        cache: dict[str, tuple[float, R]] = {}

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = _make_cache_key(args, kwargs)
            now = time.monotonic()
            cached = cache.get(key)
            if cached is not None:
                expires_at, value = cached
                if now < expires_at:
                    return value
            result = await fn(*args, **kwargs)
            cache[key] = (now + ttl_seconds, result)
            return result

        return wrapper

    return decorator
