"""Async ChEMBL ingestion: concurrent page fetching with bounded memory.

Why this exists
The synchronous client in ``chembl_client.py`` is correct and polite but slow on
full ChEMBL: it fetches one page, waits, fetches the next. Wall-clock time is
dominated by round-trip latency. This module fetches many pages concurrently
(bounded by a semaphore and a rate limiter) so latency overlaps.

Politeness is enforced by ``src.rate_limiter.AsyncRateLimiter``, a token bucket
shared by every fetcher: ``CHEMBL_RATE_LIMIT`` sustained requests/second with a
``CHEMBL_RATE_BURST`` allowance, on top of the semaphore that bounds how many
requests are in flight. Together with tenacity's exponential backoff on 429 and
transient errors, that is the full self-throttling story for this pipeline.

The important design choice is BACK-PRESSURE. A naive async ingester fires every
offset request at once and gathers all results into one giant list -- which
re-introduces the exact out-of-memory problem streaming was meant to solve. Here
a bounded ``asyncio.Queue`` sits between the fetchers (producers) and a single
consumer that batches records and hands them to a sync ``handle_batch`` callback
(the DB insert / S3 upload) running in a thread. Fetching wave N+1 overlaps with
inserting wave N, and peak memory is bounded to a few pages -- not all of ChEMBL.

The sync client remains the fallback; this module is purely additive.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import (
    CHEMBL_API_BASE,
    CHEMBL_MAX_CONCURRENCY,
    CHEMBL_MAX_MOLECULES,
    CHEMBL_PAGE_LIMIT,
    CHEMBL_RATE_BURST,
    CHEMBL_RATE_LIMIT,
)
from src.rate_limiter import AsyncRateLimiter

logger = logging.getLogger(__name__)


class ChemblRateLimited(Exception):
    """Raised on HTTP 429 so tenacity retries with backoff."""


class ChemblApiError(Exception):
    """Raised when the ChEMBL API returns a payload we cannot interpret."""


def _extract_records(payload: dict, resource: str) -> list[dict]:
    """Pull the record list out of a ChEMBL response (the first list-valued key
    that is not ``page_meta``). Same rule as the sync client."""
    for key, value in payload.items():
        if key != "page_meta" and isinstance(value, list):
            return value
    raise ChemblApiError(f"Unexpected ChEMBL response shape for {resource}: keys={list(payload.keys())}")


def plan_offsets(total: int, page_limit: int = CHEMBL_PAGE_LIMIT) -> list[int]:
    """Offsets to request for a resource of ``total`` records. Pure + testable."""
    return list(range(0, total, page_limit))


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError, ChemblRateLimited)),
    reraise=True,
)
async def _get(
    session: aiohttp.ClientSession,
    url: str,
    params: dict,
    limiter: AsyncRateLimiter,
    sem: asyncio.Semaphore,
) -> dict:
    await limiter.acquire()  # respect the sustained rate before taking a slot
    async with sem:  # bound the number of concurrent connections
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=60)) as resp:
            if resp.status == 429:
                await asyncio.sleep(5)
                raise ChemblRateLimited("ChEMBL API rate limit (HTTP 429)")
            resp.raise_for_status()
            return await resp.json()


async def _ingest(
    resource: str,
    only: str | None,
    handle_batch: Callable[[list[dict], int], None],
    max_records: int,
    buffer_size: int,
    concurrency: int,
    rate: float,
    start_offset: int = 0,
    on_checkpoint: Callable[[int], None] | None = None,
    burst: int | None = None,
) -> int:
    limiter = AsyncRateLimiter(rate, burst)
    sem = asyncio.Semaphore(concurrency)
    base = f"{CHEMBL_API_BASE}/{resource}.json"

    async with aiohttp.ClientSession() as session:
        # One cheap call to learn how many records exist.
        meta_params: dict = {"limit": 1, "offset": 0}
        if only:
            meta_params["only"] = only
        meta = await _get(session, base, meta_params, limiter, sem)
        total = int(meta.get("page_meta", {}).get("total_count", 0))
        if max_records:
            total = min(total, max_records)

        # Resume support: skip pages already durably flushed in a prior attempt
        # of this same task. Floored to a page boundary so a `start_offset` that
        # doesn't line up with CHEMBL_PAGE_LIMIT (e.g. buffer_size isn't a clean
        # multiple of it) re-fetches at most one page's worth rather than
        # silently skipping unflushed records -- handle_batch's ON CONFLICT DO
        # NOTHING makes that overlap harmless.
        resume_offset = (start_offset // CHEMBL_PAGE_LIMIT) * CHEMBL_PAGE_LIMIT
        offsets = [o for o in plan_offsets(total) if o >= resume_offset]
        if resume_offset:
            logger.info(
                "Async ingest of %s: %d records across %d pages (resuming from offset %d)",
                resource, total, len(offsets), resume_offset,
            )
        else:
            logger.info("Async ingest of %s: %d records across %d pages", resource, total, len(offsets))

        async def fetch_page(offset: int) -> list[dict]:
            params: dict = {"limit": CHEMBL_PAGE_LIMIT, "offset": offset}
            if only:
                params["only"] = only
            payload = await _get(session, base, params, limiter, sem)
            return _extract_records(payload, resource)

        loop = asyncio.get_event_loop()
        buffer: list[dict] = []
        part = 0
        total_seen = resume_offset
        flushed = resume_offset  # durably persisted so far -- what a retry should resume from

        # SINGLE-SLOT FLUSH PIPELINE. `handle_batch` (gzip + S3 upload + bulk
        # upserts) is slow and runs in a worker thread, so awaiting it inline
        # would leave the network idle for its whole duration -- fetch and flush
        # would strictly alternate and their costs would ADD. Instead we keep at
        # most ONE flush in flight and only wait for it when the next chunk is
        # ready, so wave N+1 downloads while wave N is still being written.
        # Peak memory is unchanged: the buffer plus one in-flight chunk.
        pending: tuple | None = None  # (future, flushed offset once it completes)

        async def drain() -> None:
            """Wait for the in-flight flush, then checkpoint it as durable."""
            nonlocal pending, flushed
            if pending is None:
                return
            future, flushed_after = pending
            pending = None
            await future
            flushed = flushed_after
            if on_checkpoint:
                await loop.run_in_executor(None, on_checkpoint, flushed)

        async def submit(chunk: list[dict], index: int) -> None:
            """Start flushing `chunk`, once the previous flush has landed."""
            nonlocal pending
            await drain()
            pending = (loop.run_in_executor(None, handle_batch, chunk, index), flushed + len(chunk))

        # WAVE-BASED fetching. Only `concurrency` page coroutines are ever
        # created at once -- we fetch a wave, flush it, then free EVERYTHING
        # (coroutines, futures, page lists) before the next wave. This is what
        # keeps memory flat on full ChEMBL: peak memory is one wave plus one
        # in-flight insert, independent of how many million records exist.
        # (The previous version created all ~2900 producer coroutines up front,
        # whose fixed overhead grew with the dataset and slowly leaked into OOM.)
        for wave_start in range(0, len(offsets), concurrency):
            wave = offsets[wave_start : wave_start + concurrency]
            pages = await asyncio.gather(*(fetch_page(o) for o in wave))

            capped = False
            for page in pages:
                buffer.extend(page)
                total_seen += len(page)
                if max_records and total_seen >= max_records:
                    # Trim the buffer so we keep at most max_records in total.
                    overflow = total_seen - max_records
                    if overflow:
                        buffer = buffer[: len(buffer) - overflow]
                    total_seen = max_records
                    capped = True
                    break
            del pages  # drop this wave's raw pages immediately

            # Hand whole buffers to Postgres/S3 without blocking the next fetch.
            while len(buffer) >= buffer_size:
                chunk, buffer = buffer[:buffer_size], buffer[buffer_size:]
                await submit(chunk, part)
                part += 1
                del chunk

            if capped:
                break

        # Flush whatever is left below one buffer_size, then wait for the last
        # in-flight chunk so the function only returns once everything is durable.
        if buffer:
            await submit(buffer, part)
            buffer = []
        await drain()

        logger.info("Async ingest of %s finished: %d records", resource, total_seen)
        return total_seen


def ingest_resource_async(
    resource: str,
    only: str | None,
    handle_batch: Callable[[list[dict], int], None],
    max_records: int = CHEMBL_MAX_MOLECULES,
    buffer_size: int = 20000,
    concurrency: int = CHEMBL_MAX_CONCURRENCY,
    rate: float = CHEMBL_RATE_LIMIT,
    start_offset: int = 0,
    on_checkpoint: Callable[[int], None] | None = None,
    burst: int | None = CHEMBL_RATE_BURST,
) -> int:
    """Fetch ``resource`` concurrently and feed record batches to ``handle_batch``.

    ``handle_batch(records, part_index)`` is a plain sync function (e.g. upload
    raw JSON + insert into Postgres). It is called once per buffered batch, in
    order-ish, from a worker thread. Returns the number of records ingested.

    ``start_offset`` resumes a previously interrupted run instead of starting
    over at 0 (see ``get_checkpoint``/``set_checkpoint`` in ``src/db_utils.py``).
    ``on_checkpoint(offset)``, if given, is called after every durable flush so
    the caller can persist how far resume should pick up from next time.

    ``rate``/``burst`` configure the shared token bucket
    (``src.rate_limiter.AsyncRateLimiter``): at most ``rate`` sustained requests
    per second, allowing a burst of ``burst`` to start together.
    """
    return asyncio.run(
        _ingest(
            resource, only, handle_batch, max_records, buffer_size, concurrency, rate,
            start_offset, on_checkpoint, burst,
        )
    )
