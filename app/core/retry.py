"""Exponential backoff with jitter for transient upstream failures (rate limits, 5xx, timeouts)."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
log = logging.getLogger("retry")

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
_RETRYABLE_NAMES = {"APIConnectionError", "APITimeoutError"}


def is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in RETRYABLE_STATUS
    return isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in _RETRYABLE_NAMES


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    should_retry: Callable[[BaseException], bool] = is_retryable,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call fn(); retry retryable errors up to `attempts` total tries. Non-retryable errors raise at once."""
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= attempts or not should_retry(exc):
                raise
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.5 + rng() / 2)
            log.warning(
                "retrying after transient error",
                extra={"attempt": attempt, "error": type(exc).__name__, "delay_s": round(delay, 2)},
            )
            await sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
