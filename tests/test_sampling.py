"""Tests for the reservoir sampler used to choose the source molecules.

The property that matters is UNIFORMITY over a stream whose length isn't known
in advance, that is what makes it safe to sample the 100 sources during the
fingerprint pass instead of querying silver.molecule afterwards.
"""

import random

from src.sampling import ReservoirSampler


def test_returns_everything_when_stream_is_shorter_than_k():
    # A capped smoke run has fewer molecules than N_SOURCE_MOLECULES; that must
    # yield every one of them rather than an error or a short sample.
    sampler = ReservoirSampler(10, random.Random(0))
    sampler.offer_many(["a", "b", "c"])
    assert sampler.result() == ["a", "b", "c"]
    assert sampler.seen == 3


def test_returns_exactly_k_distinct_items_when_stream_is_longer():
    sampler = ReservoirSampler(5, random.Random(0))
    sampler.offer_many(range(1000))
    result = sampler.result()
    assert len(result) == len(set(result)) == 5
    assert sampler.seen == 1000


def test_chunked_offers_match_one_big_offer():
    # compute_fingerprints_dag feeds the sampler one 20k chunk at a time; that
    # must be indistinguishable from offering the whole stream at once.
    whole = ReservoirSampler(10, random.Random(5))
    whole.offer_many(range(300))

    chunked = ReservoirSampler(10, random.Random(5))
    for start in range(0, 300, 37):  # deliberately uneven chunk boundaries
        chunked.offer_many(range(start, min(start + 37, 300)))

    assert whole.result() == chunked.result()


def test_sampling_is_approximately_uniform():
    # Algorithm R gives every item probability k/n. Over many trials each item in
    # a small population should appear about equally often, this catches the
    # classic bug of biasing toward the head of the stream.
    population = list(range(10))
    counts = {item: 0 for item in population}
    rng = random.Random(2024)
    trials = 4000
    for _ in range(trials):
        sampler = ReservoirSampler(3, rng)
        sampler.offer_many(population)
        for item in sampler.result():
            counts[item] += 1

    expected = trials * 3 / len(population)
    for item, count in counts.items():
        assert 0.8 * expected < count < 1.2 * expected, f"item {item} drawn {count}x, expected ~{expected}"
