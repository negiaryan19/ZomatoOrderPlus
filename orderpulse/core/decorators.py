"""Typed production decorators for retries, latency logging, and TTL caching."""

import asyncio
import functools
import inspect
import json
import random
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, ParamSpec, TypeVar, cast
from weakref import WeakKeyDictionary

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
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and 400 <= exc.response.status_code < 500
                        and exc.response.status_code not in {408, 429}
                    ):
                        raise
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


def _clone_cached(value: R) -> R:
    """Return a shallow copy of mutable collection results to prevent caller mutation."""
    if isinstance(value, (list, dict, set)):
        return cast(R, value.copy())
    return value


def _make_cache_key(
    sig: inspect.Signature,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    has_instance: bool,
) -> str:
    """Build a canonical cache key normalizing positional and keyword arguments."""
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    items = list(bound.arguments.items())
    if has_instance and items:
        items = items[1:]
    return json.dumps(items, sort_keys=True, default=str)


def ttl_cache(
    ttl_seconds: float = 300.0,
    max_size: int = 512,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Cache async function results in memory with per-instance isolation and LRU eviction.

    Args:
        ttl_seconds: Entry time-to-live in seconds.
        max_size: Maximum entries per cache bucket before evicting oldest entries.

    Returns:
        Decorator preserving the wrapped async function's signature.
    """
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be > 0")
    if max_size < 1:
        raise ValueError("max_size must be >= 1")

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        sig = inspect.signature(fn)
        global_cache: OrderedDict[str, tuple[float, R]] = OrderedDict()
        instance_caches: WeakKeyDictionary[object, OrderedDict[str, tuple[float, R]]] = (
            WeakKeyDictionary()
        )

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            instance = args[0] if args and hasattr(args[0], "__dict__") else None
            has_instance = instance is not None
            if instance is not None:
                try:
                    bucket = instance_caches.get(instance)
                    if bucket is None:
                        bucket = OrderedDict()
                        instance_caches[instance] = bucket
                except TypeError:
                    bucket = global_cache
                    has_instance = False
            else:
                bucket = global_cache

            key = _make_cache_key(sig, args, kwargs, has_instance=has_instance)
            now = time.monotonic()
            cached = bucket.get(key)
            if cached is not None:
                expires_at, value = cached
                if now < expires_at:
                    bucket.move_to_end(key)
                    return _clone_cached(value)
                del bucket[key]

            result = await fn(*args, **kwargs)
            expired = [k for k, (exp, _) in bucket.items() if exp <= now]
            for exp_key in expired:
                del bucket[exp_key]
            while len(bucket) >= max_size:
                bucket.popitem(last=False)
            bucket[key] = (now + ttl_seconds, _clone_cached(result))
            return _clone_cached(result)

        return wrapper

    return decorator
