"""Deterministic pseudo-randomness for schema data generators.

Generated data must be identical on every machine and every supported Python version,
because task gold answers depend on it. Python only guarantees that
``random.Random(seed).random()`` yields the same sequence across versions; the helper
methods (``randint``, ``choice``, ``shuffle``, ``sample``) are explicitly allowed to
change. So everything here is built from ``random()`` alone, using only IEEE-754
arithmetic (no ``math`` transcendental functions, whose last bit can vary by platform).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


class DetRandom:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def random(self) -> float:
        return self._rng.random()

    def randint(self, low: int, high: int) -> int:
        """Uniform integer in [low, high], inclusive."""
        if high < low:
            raise ValueError("high < low")
        return low + int(self._rng.random() * (high - low + 1))

    def chance(self, probability: float) -> bool:
        return self._rng.random() < probability

    def choice(self, items: Sequence[T]) -> T:
        return items[self.randint(0, len(items) - 1)]

    def weighted_choice(self, items: Sequence[T], weights: Sequence[int]) -> T:
        """Pick by integer weights (integers keep the cumulative sums exact)."""
        if len(items) != len(weights) or not items:
            raise ValueError("items and weights must be the same non-zero length")
        target = self.randint(1, sum(weights))
        running = 0
        for item, weight in zip(items, weights, strict=True):
            running += weight
            if target <= running:
                return item
        raise AssertionError("unreachable")

    def shuffle(self, items: list[T]) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.randint(0, i)
            items[i], items[j] = items[j], items[i]

    def sample(self, items: Sequence[T], k: int) -> list[T]:
        if k > len(items):
            raise ValueError("sample larger than population")
        pool = list(items)
        self.shuffle(pool)
        return pool[:k]

    def bell_int(self, low: int, high: int) -> int:
        """Integer in [low, high] with a bell-shaped distribution (mean of three uniforms)."""
        total = self._rng.random() + self._rng.random() + self._rng.random()
        return low + int(total / 3 * (high - low + 1))
