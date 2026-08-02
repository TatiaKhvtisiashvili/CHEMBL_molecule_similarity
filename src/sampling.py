"""Uniform random sampling over a stream that is never fully in memory.

The 100 source molecules must be drawn from the molecules that actually HAVE a
fingerprint, not from ``silver.molecule``. Those two populations differ: RDKit
rejects a small number of SMILES that survived the silver filter, and
``compute_fingerprints_df`` drops them. Sampling from silver could therefore pick
a molecule with no fingerprint, which then vanishes from every downstream stage
without anything failing, 97 sources and 970 fact rows, all green.

Sampling from the fingerprints instead is awkward the obvious way: they exist
only as ~145 Parquet parts in S3 (~2.9M rows), and neither re-downloading them
nor holding 2.9M ids in RAM is acceptable.

Algorithm R (Vitter) removes the problem. ``compute_fingerprints_dag`` already
holds each chunk of fingerprints in memory as it writes it, so offering those ids
to a reservoir as they go by costs one pass it was making anyway, no extra I/O,
and O(k) memory, 100 short strings, regardless of how large ChEMBL is. Every
id in the reservoir is one whose fingerprint was written, by construction.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import TypeVar

T = TypeVar("T")


class ReservoirSampler:
    """Uniform sample of `k` items from a stream of unknown length (Algorithm R).

    Each item that has been offered is in the reservoir with probability
    k/n, where n is the number offered so far, no matter the order they
    arrived in, and without knowing n in advance.

        sampler = ReservoirSampler(100, random.Random())
        for chunk in stream:
            sampler.offer_many(chunk)
        chosen = sampler.result()

    Pass a seeded ``random.Random`` for a reproducible draw; the default
    (unseeded) instance seeds itself from the OS entropy pool, which is what
    "choose N random molecules" asks for. A dedicated instance rather than the
    global ``random`` module, so nothing else in the process can consume from or
    reseed the same sequence.
    """

    def __init__(self, k: int, rng: random.Random | None = None) -> None:
        if k < 0:
            raise ValueError("k must not be negative")
        self.k = k
        self._rng = rng if rng is not None else random.Random()
        self._reservoir: list[T] = []
        self._seen = 0

    @property
    def seen(self) -> int:
        """How many items have been offered so far."""
        return self._seen

    def offer(self, item: T) -> None:
        self._seen += 1
        if len(self._reservoir) < self.k:
            self._reservoir.append(item)
            return
        if self.k == 0:
            return
        # Item n survives with probability k/n; if it does, it evicts a uniformly
        # chosen incumbent. That is what keeps the sample uniform over the whole
        # stream rather than biased toward its start.
        j = self._rng.randrange(self._seen)
        if j < self.k:
            self._reservoir[j] = item

    def offer_many(self, items: Iterable[T]) -> None:
        for item in items:
            self.offer(item)

    def result(self) -> list[T]:
        """The sample, sorted for a stable, diffable artefact."""
        return sorted(self._reservoir)
