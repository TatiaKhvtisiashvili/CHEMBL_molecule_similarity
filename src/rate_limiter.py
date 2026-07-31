"""Token-bucket rate limiters for the ChEMBL API.

The ChEMBL web service is a shared public resource and asks clients to be polite;
hammering it triggers HTTP 429 and can get an IP throttled. These limiters cap the
sustained request rate and smooth bursts, which is the instructor-suggested
companion to the retry/backoff already in the clients.

Two implementations, one algorithm:

``RateLimiter``
    Thread-safe, blocking. Used by the synchronous client
    (``src/chembl_client.py``), which is the documented fallback path.

``AsyncRateLimiter``
    The same token bucket for asyncio, used by the concurrent ingester
    (``src/chembl_async.py``) that the pipeline actually runs. It awaits instead
    of sleeping, so a throttled fetcher yields the event loop to the ones that
    still have tokens rather than stalling every coroutine.

Both live here so "how the pipeline throttles itself" is one file, and so the
burst semantics can't drift apart between the two paths -- they share the tests
in ``tests/test_rate_limiter.py``.
"""

from __future__ import annotations

import asyncio
import threading
import time


def _capacity(rate: float, burst: int | None) -> float:
    """Bucket size: explicit `burst`, else one second's worth of tokens (min 1)."""
    return float(burst if burst is not None else max(1, int(rate)))


class RateLimiter:
    """Classic token bucket, thread-safe and blocking.

    A bucket holds up to `burst` tokens and refills at `rate` tokens/second.
    Each request consumes one token; if none are available, `acquire` blocks
    just long enough for the next token to accrue.

    Example:
        limiter = RateLimiter(rate=3, burst=5)  # ~3 req/s, bursts up to 5
        limiter.acquire()                       # call before each request
    """

    def __init__(self, rate: float, burst: int | None = None) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.rate = float(rate)
        self.capacity = _capacity(self.rate, burst)
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        self._last = now
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)

    def acquire(self, tokens: int = 1) -> float:
        """Block until `tokens` are available. Returns the time spent waiting."""
        waited = 0.0
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                sleep_for = deficit / self.rate
            time.sleep(sleep_for)
            waited += sleep_for


class AsyncRateLimiter:
    """The same token bucket for asyncio.

    Caps the sustained request rate across every concurrent fetcher. Paired with
    a ``asyncio.Semaphore`` in the caller, which bounds how many requests are in
    flight at once, the two give "<= rate> requests/second, <= concurrency> at a
    time".

    Burst matters here in a way it doesn't for the serial client. Without it (a
    strict one-request-per-interval spacer) the fetcher is serialised into a
    single request at a time no matter how large ``CHEMBL_MAX_CONCURRENCY`` is,
    because every coroutine has to wait out the full interval behind the last
    one -- which silently undoes the concurrency this module exists for. A bucket
    of `burst` tokens lets a wave of fetchers start together and then settle to
    the sustained rate.

    The lock is held across the wait, so queued callers are served in order and
    can't all wake at once and overdraw the bucket.
    """

    def __init__(self, rate: float, burst: int | None = None) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.rate = float(rate)
        self.capacity = _capacity(self.rate, burst)
        self._tokens = self.capacity
        # Set on first acquire: loop.time() needs a running loop, and the limiter
        # is normally constructed before the loop starts.
        self._last: float | None = None
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1) -> float:
        """Await until `tokens` are available. Returns the time spent waiting."""
        loop = asyncio.get_running_loop()  # acquire is only ever called from inside the loop
        waited = 0.0
        async with self._lock:
            if self._last is None:
                self._last = loop.time()
            while True:
                now = loop.time()
                elapsed = now - self._last
                self._last = now
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                sleep_for = (tokens - self._tokens) / self.rate
                await asyncio.sleep(sleep_for)
                waited += sleep_for
