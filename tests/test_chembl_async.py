"""Tests for the async ChEMBL ingester.

These never hit the network: the whole flow is exercised by monkeypatching the
single ``_get`` coroutine with a fake paginated resource. This verifies the two
things that matter, correct pagination and BOUNDED batching (back-pressure),
without depending on ChEMBL being reachable.
"""

import asyncio

import pytest

from src import chembl_async


def test_plan_offsets():
    assert chembl_async.plan_offsets(0, page_limit=1000) == []
    assert chembl_async.plan_offsets(2500, page_limit=1000) == [0, 1000, 2000]
    assert chembl_async.plan_offsets(2000, page_limit=1000) == [0, 1000]


def test_extract_records_picks_the_list_key():
    payload = {"page_meta": {"total_count": 2}, "molecules": [{"a": 1}, {"a": 2}]}
    assert chembl_async._extract_records(payload, "molecule") == [{"a": 1}, {"a": 2}]


def test_extract_records_raises_on_bad_shape():
    with pytest.raises(chembl_async.ChemblApiError):
        chembl_async._extract_records({"page_meta": {}}, "molecule")


def _fake_resource(total: int, page_limit: int = 1000):
    """Build a fake `_get` that serves `total` records as paginated JSON."""

    async def fake_get(session, url, params, limiter, sem):
        if params.get("limit") == 1:  # the total_count probe
            return {"page_meta": {"total_count": total}}
        offset = params["offset"]
        end = min(offset + page_limit, total)
        return {"page_meta": {"total_count": total}, "molecules": [{"i": i} for i in range(offset, end)]}

    return fake_get


def _run_ingest(
    total, buffer_size, monkeypatch, max_records=0, page_limit=1000, start_offset=0, on_checkpoint=None
):
    monkeypatch.setattr(chembl_async, "_get", _fake_resource(total, page_limit))
    monkeypatch.setattr(chembl_async, "CHEMBL_PAGE_LIMIT", page_limit)

    seen = []
    batch_sizes = []

    def handle_batch(records, part):
        batch_sizes.append(len(records))
        seen.extend(records)

    ingested = asyncio.run(
        chembl_async._ingest(
            "molecule", None, handle_batch,
            max_records=max_records, buffer_size=buffer_size, concurrency=4, rate=1000.0,
            start_offset=start_offset, on_checkpoint=on_checkpoint,
        )
    )
    return ingested, seen, batch_sizes


def test_ingests_every_record_once(monkeypatch):
    ingested, seen, _ = _run_ingest(total=2500, buffer_size=1000, monkeypatch=monkeypatch)
    assert ingested == 2500
    assert [r["i"] for r in sorted(seen, key=lambda r: r["i"])] == list(range(2500))
    assert len(seen) == len(set(r["i"] for r in seen))  # no duplicates


def test_batches_are_bounded_by_buffer_size(monkeypatch):
    # Back-pressure guarantee: no batch handed to the DB exceeds buffer_size.
    _, _, batch_sizes = _run_ingest(total=5000, buffer_size=1000, monkeypatch=monkeypatch)
    assert batch_sizes  # something was flushed
    assert max(batch_sizes) <= 1000


def test_respects_max_records_cap(monkeypatch):
    ingested, seen, _ = _run_ingest(total=10000, buffer_size=500, monkeypatch=monkeypatch, max_records=1200)
    assert ingested == 1200
    assert len(seen) == 1200


def test_resume_skips_flushed_records_and_floors_to_a_page_boundary(monkeypatch):
    # A prior attempt flushed the first 2000 records; resuming must not re-yield
    # them to handle_batch.
    ingested, seen, _ = _run_ingest(total=2500, buffer_size=500, monkeypatch=monkeypatch, start_offset=2000)
    assert ingested == 2500
    assert [r["i"] for r in sorted(seen, key=lambda r: r["i"])] == list(range(2000, 2500))

    # An offset that isn't page-aligned (page_limit=1000) must floor DOWN to the
    # last full page rather than resuming at 1500 and silently dropping 1000-1499.
    ingested, seen, _ = _run_ingest(total=2500, buffer_size=500, monkeypatch=monkeypatch, start_offset=1500)
    assert ingested == 2500
    assert [r["i"] for r in sorted(seen, key=lambda r: r["i"])] == list(range(1000, 2500))


def test_checkpoint_called_with_increasing_offsets_ending_at_total(monkeypatch):
    checkpoints = []
    ingested, _, _ = _run_ingest(
        total=2500, buffer_size=500, monkeypatch=monkeypatch, on_checkpoint=checkpoints.append
    )
    assert checkpoints == sorted(checkpoints)
    assert checkpoints[-1] == ingested == 2500


def test_ingest_builds_its_limiter_from_the_configured_rate_and_burst(monkeypatch):
    """The politeness settings must actually reach the token bucket.

    Regression guard: the previous limiter took only a rate and ignored burst
    entirely, so CHEMBL_RATE_BURST was documented but inert -- and the async
    fetcher was serialised to one request per interval no matter how high
    CHEMBL_MAX_CONCURRENCY was set.
    """
    built = []

    class RecordingLimiter:
        def __init__(self, rate, burst=None):
            built.append((rate, burst))

        async def acquire(self, tokens=1):
            return 0.0

    monkeypatch.setattr(chembl_async, "AsyncRateLimiter", RecordingLimiter)
    monkeypatch.setattr(chembl_async, "_get", _fake_resource(100, 1000))
    monkeypatch.setattr(chembl_async, "CHEMBL_PAGE_LIMIT", 1000)

    asyncio.run(
        chembl_async._ingest(
            "molecule", None, lambda records, part: None,
            max_records=0, buffer_size=50, concurrency=4, rate=7.5, burst=9,
        )
    )
    assert built == [(7.5, 9)]
