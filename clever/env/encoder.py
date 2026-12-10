"""Encoders: a game from one seat's view as a flat vector of floats, for a network.

:class:`FlatEncoder` (``flat-v1``) reads the :class:`~clever.engine.Game` directly rather than an
:class:`~clever.engine.Observation`, which would cost as much as the game itself. The vector is a
global block, then one block per seat **from the observer on** (own sheet first, then the next seats
in turn order), padded with empty blocks up to four seats, so one network fits every player count.

* **Global:** players, round and rounds left, the part of the turn, the roll, the open decision
  (when the observer decides), whose turn it is (relative to the observer), every die (value,
  where it lies, whether the observer already took it as an extra die), and the bonus being placed
  (X or number, its number, the areas it may go to).
* **Per seat:** present; each area's :meth:`~clever.areas.Area.features` (so new area kinds bring
  their own encoding); each area's points; foxes and their points; per action track the actions
  available and earned; the total.

A seat's block depends only on its sheet, so it is cached on the player by
``PlayerState.version`` (like the observation's views) and shared by every observer.
"""

from __future__ import annotations

from clever.engine import (
    ACTIVE,
    FIELD,
    GIFTS,
    PASSIVE,
    PLATTER,
    POOL,
    SOLO_PASSIVE,
    DecisionKind,
    Game,
    PlayerState,
    compile_sheet,
)
from clever.sheets import CHOICE, MARK, NUMBER, Sheet

MAX_PLAYERS = 4
PARTS = (GIFTS, ACTIVE, PASSIVE, SOLO_PASSIVE)
LOCATIONS = (POOL, FIELD, PLATTER)
DECISIONS = tuple(DecisionKind)
ROLLS = 4  # 0 (no roll in this part) to 3
POINTS_SCALE = 100.0  # area and fox points
TOTAL_SCALE = 300.0
DEFAULT_ENCODER = 'flat-v1'
FEATURE_CACHE = 100_000  # area states whose features are kept (most moves change one area)


class FlatEncoder:
    """The ``flat-v1`` encoding of a variant (see the module docstring)."""

    name = 'flat-v1'

    def __init__(self, sheet: Sheet) -> None:
        self.sheet = sheet
        self.areas = compile_sheet(sheet).areas
        self.area_ids = tuple(self.areas)
        self.dice = tuple(sheet.dice)
        self.tracks = dict(sheet.actions)
        self.max_rounds = max(sheet.rounds.values())
        self.global_size = (
            MAX_PLAYERS  # players
            + self.max_rounds
            + 1  # round, rounds left
            + len(PARTS)
            + ROLLS
            + len(DECISIONS)
            + MAX_PLAYERS
            + 1  # whose turn: an offset from the observer, or nobody's (the solo passive turn, gifts)
            + len(self.dice) * (6 + len(LOCATIONS) + 1)
            + 4
            + len(self.area_ids)  # the bonus being placed
        )
        self.seat_size = (
            1
            + sum(area.feature_size for area in self.areas.values())
            + len(self.area_ids)
            + 2
            + 2 * len(self.tracks)
            + 1
        )
        self.size = self.global_size + MAX_PLAYERS * self.seat_size
        self._absent = (0.0,) * self.seat_size
        self._features: dict[tuple[str, tuple[int, ...]], list[float]] = {}  # (area, state) -> features

    def encode(self, game: Game, seat: int) -> list[float]:
        """The game from ``seat``'s view."""
        out = self._global(game, seat)
        n = game.n
        for offset in range(MAX_PLAYERS):
            out.extend(self._seat(game.players[(seat + offset) % n]) if offset < n else self._absent)
        return out

    def _global(self, game: Game, seat: int) -> list[float]:
        v = [0.0] * self.global_size
        v[game.n - 1] = 1.0
        i = MAX_PLAYERS
        if game.round:
            v[i + game.round - 1] = 1.0
        i += self.max_rounds
        v[i] = (game.rounds - game.round) / self.max_rounds
        i += 1
        v[i + PARTS.index(game.part)] = 1.0
        i += len(PARTS)
        v[i + game.roll_number] = 1.0
        i += ROLLS
        decision = game.decision
        if decision is not None and seat in decision.seats:
            v[i + DECISIONS.index(decision.kind)] = 1.0
        i += len(DECISIONS)
        active = game.active
        on_turn = game.part in (ACTIVE, PASSIVE) and active is not None
        v[i + ((active - seat) % game.n if on_turn and active is not None else MAX_PLAYERS)] = 1.0
        i += MAX_PLAYERS + 1
        extra = game.extra_used[seat]
        for die in self.dice:
            value = game.values[die]
            if value:
                v[i + value - 1] = 1.0
            v[i + 6 + LOCATIONS.index(game.location[die])] = 1.0
            if die in extra:
                v[i + 9] = 1.0
            i += 10
        bonus = game.bonus
        if bonus is not None:
            options = bonus.options if bonus.kind == CHOICE else (bonus,)
            v[i] = 1.0
            for option in options:
                if option.kind == MARK:
                    v[i + 1] = 1.0
                elif option.kind == NUMBER and option.value is not None:
                    v[i + 2] = 1.0
                    v[i + 3] = max(v[i + 3], option.value / 6.0)
                for area_id in option.areas:
                    v[i + 4 + self.area_ids.index(area_id)] = 1.0
        return v

    def _seat(self, player: PlayerState) -> tuple[float, ...]:
        cached = player.encoded
        if cached is not None and cached[0] == player.version and cached[1] == self.name:
            return cached[2]
        score = player.score(self.areas)
        block = [1.0]
        features = self._features
        if len(features) > FEATURE_CACHE:
            features.clear()
        for area_id, area in self.areas.items():
            state = player.areas[area_id]
            key = (area_id, tuple(state))
            cached_features = features.get(key)
            if cached_features is None:
                cached_features = features[key] = area.features(state)
            block.extend(cached_features)
        block.extend(score.areas[area_id] / POINTS_SCALE for area_id in self.area_ids)
        block.append(player.foxes / 5.0)
        block.append(score.fox_points / POINTS_SCALE)
        for action, length in self.tracks.items():
            block.append(player.available(action) / length)
            block.append(player.earned[action] / length)
        block.append(score.total / TOTAL_SCALE)
        result = tuple(block)
        player.encoded = (player.version, self.name, result)
        return result


ENCODERS: dict[str, type[FlatEncoder]] = {FlatEncoder.name: FlatEncoder}


def build_encoder(name: str, sheet: Sheet) -> FlatEncoder:
    """An encoder by name for a variant."""
    try:
        return ENCODERS[name](sheet)
    except KeyError:
        raise ValueError(f'unknown encoder {name!r}; known: {", ".join(ENCODERS)}') from None
