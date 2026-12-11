"""A player's score sheet state and its scoring.

**Caches:** a player's score and its observation view are cached until the sheet changes, keyed by
:attr:`PlayerState.version`. Every change goes through :meth:`PlayerState.enter`,
:meth:`~PlayerState.add_fox`, :meth:`~PlayerState.unlock`, :meth:`~PlayerState.spend` or
:meth:`~PlayerState.restore`, which bump the version; never change ``areas``, ``foxes``, ``earned``
or ``used`` directly (tests may, before anything was scored or observed).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from clever.areas import Area, State
from clever.sheets import Bonus

if TYPE_CHECKING:
    from clever.engine.observation import SheetView

# A player's sheet as an immutable value: the area states (in the sheet's area order), foxes, and the
# actions earned and used (in the sheet's action order).
PlayerSnapshot = tuple[tuple[tuple[int, ...], ...], int, tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class ScoreBreakdown:
    """Points per area, the foxes and what each is worth, and the total."""

    areas: Mapping[str, int] = field(hash=False)
    foxes: int
    fox_value: int
    total: int

    @property
    def fox_points(self) -> int:
        return self.foxes * self.fox_value

    @property
    def best_area(self) -> int:
        """The tie-break: the highest single area score."""
        return max(self.areas.values(), default=0)


class PlayerState:
    """One player's sheet: a state list per area, foxes, and the action tracks."""

    def __init__(self, areas: dict[str, Area], tracks: dict[str, int]) -> None:
        self.areas: dict[str, State] = {area_id: area.new_state() for area_id, area in areas.items()}
        self.foxes = 0
        self.tracks = dict(tracks)  # action -> track length
        self.earned: dict[str, int] = {action: 0 for action in tracks}
        self.used: dict[str, int] = {action: 0 for action in tracks}
        self.version = 0  # bumped on every change; keys the caches
        self._score: tuple[int, ScoreBreakdown] | None = None
        self.view: tuple[int, SheetView] | None = None  # the observation's cached view (observation.py)
        self.encoded: tuple[int, str, tuple[float, ...]] | None = None  # an encoder's block (clever.env)
        self._snapshot: tuple[int, PlayerSnapshot] | None = None

    def copy(self) -> PlayerState:
        """An independent duplicate, for agents to try moves on; the caches start empty."""
        other = PlayerState.__new__(PlayerState)
        other.areas = {area_id: list(state) for area_id, state in self.areas.items()}
        other.foxes = self.foxes
        other.tracks = self.tracks  # read-only
        other.earned = dict(self.earned)
        other.used = dict(self.used)
        other.version = 0
        other._score = None
        other.view = None
        other.encoded = None
        other._snapshot = None
        return other

    def enter(self, area: Area, field: int, value: int | None) -> list[Bonus]:
        """Fill a field of one of the sheet's areas; returns the bonuses earned."""
        self.version += 1
        return area.apply(self.areas[area.id], field, value)

    def add_fox(self) -> None:
        self.foxes += 1
        self.version += 1

    def available(self, action: str) -> int:
        """Unlocked and not yet spent (0 for a track the sheet does not have)."""
        return self.earned.get(action, 0) - self.used.get(action, 0)

    def unlock(self, action: str) -> bool:
        """Circle the next slot of a track; ``False`` if the track is full (the action is lost)."""
        if self.earned[action] >= self.tracks[action]:
            return False
        self.earned[action] += 1
        self.version += 1
        return True

    def spend(self, action: str) -> None:
        if not self.available(action):
            raise ValueError(f'no {action} action available')
        self.used[action] += 1
        self.version += 1

    def snapshot(self) -> PlayerSnapshot:
        """The sheet as an immutable value (cached until the sheet changes)."""
        cached = self._snapshot
        if cached is not None and cached[0] == self.version:
            return cached[1]
        snapshot = (
            tuple(map(tuple, self.areas.values())),
            self.foxes,
            tuple(self.earned.values()),
            tuple(self.used.values()),
        )
        self._snapshot = (self.version, snapshot)
        return snapshot

    def restore(self, snapshot: PlayerSnapshot) -> None:
        """Set the sheet to a :meth:`snapshot` (of a sheet of the same variant)."""
        areas, self.foxes, earned, used = snapshot
        for state, saved in zip(self.areas.values(), areas, strict=True):
            state[:] = saved
        self.earned = dict(zip(self.earned, earned, strict=True))
        self.used = dict(zip(self.used, used, strict=True))
        self.version += 1

    def score(self, areas: dict[str, Area]) -> ScoreBreakdown:
        """The current points, cached until the sheet changes; the result is read-only."""
        cached = self._score
        if cached is not None and cached[0] == self.version:
            return cached[1]
        points = {area_id: area.score(self.areas[area_id]) for area_id, area in areas.items()}
        fox_value = min(points.values(), default=0)
        total = sum(points.values()) + self.foxes * fox_value
        result = ScoreBreakdown(MappingProxyType(points), self.foxes, fox_value, total)
        self._score = (self.version, result)
        return result


def ranks(scores: list[ScoreBreakdown]) -> list[int]:
    """Rank per seat (1 = winner): by total, then by the best single area; full ties share a rank."""
    keys = [(s.total, s.best_area) for s in scores]
    return [1 + sum(1 for other in keys if other > key) for key in keys]
