"""Tests for the token-bucket rate limiters.

Both implementations are covered, because the whole point of keeping them in one
module is that their burst semantics cannot drift apart. The construction rules
they share are asserted against both classes at once; the timing behaviour is
asserted where it matters -- once for the blocking limiter used by the
synchronous fallback client, and then on the asyncio one the concurrent ingester
actually runs, where a wave of fetchers must be able to start together.
"""

import asyncio
import time

import pytest

from src.rate_limiter import AsyncRateLimiter, RateLimiter


def test_rejects_non_positive_rate():
    for cls in (RateLimiter, AsyncRateLimiter):
        with pytest.raises(ValueError):
            cls(rate=0)
        with pytest.raises(ValueError):
            cls(rate=-1)


def test_burst_defaults_to_rate():
    """capacity IS the burst: leaving it unset must not silently give a bucket of 1."""
    assert RateLimiter(rate=5).capacity == 5
    assert AsyncRateLimiter(rate=5).capacity == 5


def test_initial_burst_is_not_throttled():
    """The first `burst` requests should return effectively immediately."""
    limiter = RateLimiter(rate=2, burst=5)
    start = time.monotonic()
    for _ in range(5):
        limiter.acquire()
    assert time.monotonic() - start < 0.1


def test_exceeding_burst_forces_a_wait():
    """The 3rd request against a 2-token bucket must wait ~1/rate seconds."""
    limiter = RateLimiter(rate=10, burst=2)
    limiter.acquire()
    limiter.acquire()
    waited = limiter.acquire()
    assert waited >= 0.05  # ~1/10s, allowing scheduling slack


# --- AsyncRateLimiter: the limiter the pipeline's ingest path actually uses ---


def _run(coro):
    return asyncio.run(coro)


def test_async_initial_burst_is_not_throttled():
    async def scenario():
        limiter = AsyncRateLimiter(rate=2, burst=5)
        return [await limiter.acquire() for _ in range(5)]

    assert _run(scenario()) == [0.0] * 5


def test_async_burst_lets_concurrent_fetchers_start_together():
    """This is the behaviour the old min-interval spacer did NOT have.

    Without a bucket, `burst` concurrent fetchers are serialised one per
    interval, which silently undoes CHEMBL_MAX_CONCURRENCY. With one, a whole
    wave starts at once and only then settles to the sustained rate.
    """

    async def scenario():
        limiter = AsyncRateLimiter(rate=2, burst=8)
        start = asyncio.get_running_loop().time()
        await asyncio.gather(*(limiter.acquire() for _ in range(8)))
        return asyncio.get_running_loop().time() - start

    assert _run(scenario()) < 0.1


def test_async_sustained_rate_is_bounded_across_concurrent_callers():
    """Beyond the burst, the bucket throttles the whole group, not each caller."""

    async def scenario():
        limiter = AsyncRateLimiter(rate=50, burst=1)
        start = asyncio.get_running_loop().time()
        await asyncio.gather(*(limiter.acquire() for _ in range(20)))
        return asyncio.get_running_loop().time() - start

    assert _run(scenario()) >= 19 / 50 * 0.8  # allow 20% timing slack
