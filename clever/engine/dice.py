"""Where the dice come from: a seeded RNG, or the rolls of a record.

A roll returns the dice in **landing order** (closest to the silver platter first) with their
values. The order breaks the solo game's ties for the platter, as the rulebook's "the die that
landed closest to the platter" does, and since it is part of the roll, a replay needs no RNG.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from typing import Protocol

Roll = list[tuple[str, int]]


class DiceSource(Protocol):
    def roll(self, dice: Sequence[str]) -> Roll:
        """Roll the given dice; return ``(colour, value)`` pairs in landing order."""


class RandomDice:
    """Fair dice from a seeded RNG."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def roll(self, dice: Sequence[str]) -> Roll:
        order = list(dice)
        self.rng.shuffle(order)
        rand = self.rng.random
        return [(die, int(rand() * 6) + 1) for die in order]


class ScriptedDice:
    """Replays recorded rolls, checking that the same dice are rolled."""

    def __init__(self, rolls: Iterable[Roll]) -> None:
        self._rolls = iter(rolls)

    def roll(self, dice: Sequence[str]) -> Roll:
        try:
            result = next(self._rolls)
        except StopIteration:
            raise ValueError('the record has no more rolls') from None
        if sorted(d for d, _ in result) != sorted(dice):
            raise ValueError(f'the record rolls {[d for d, _ in result]}, the game rolls {list(dice)}')
        return [(d, int(v)) for d, v in result]


class ContinuedDice:
    """Replays recorded rolls first, then rolls from another source (how a fork catches up)."""

    def __init__(self, rolls: Sequence[Roll], then: DiceSource) -> None:
        self._recorded = ScriptedDice(rolls)
        self.pending = len(rolls)  # recorded rolls not yet replayed
        self.then = then

    def roll(self, dice: Sequence[str]) -> Roll:
        if self.pending:
            self.pending -= 1
            return self._recorded.roll(dice)
        return self.then.roll(dice)
