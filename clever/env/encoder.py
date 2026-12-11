"""Encoders: a game from one seat's view as a flat vector of floats, for a network.

:class:`FlatEncoder` (``flat-v1``) reads the :class:`~clever.engine.Game` directly rather than an
:class:`~clever.engine.Observation`, which would cost as much as the game itself. The vector is a
global block, then one block per seat **from the observer on** (own sheet first, then the next seats
in turn order), padded with empty blocks up to four seats, so one network fits every player count.

* **Global:** players, round and rounds left, the part of the turn, the roll, the open decision
  (when the observer decides), whose turn it is (relative to the observer), every die (value,
  where it lies, whether the observer already took it as an extra die), and the bonus being placed
  (X or number, its number, the areas it may go to; a ``?`` bonus sets both flags and no number).
  ``flat-v1`` knows the decision kinds of the first game; a later kind is encoded as the one it is
  part of (a return before a roll: the active pick).
* **Per seat:** present; each area's :meth:`~clever.areas.Area.features` (so new area kinds bring
  their own encoding); each area's points; foxes and their points; per action track the actions
  available and earned; the total.

A seat's block depends only on its sheet, so it is cached on the player by
``PlayerState.version`` (like the observation's views) and shared by every observer.

:meth:`FlatEncoder.encode_observation` gives the same vector from an
:class:`~clever.engine.Observation`, for agents (a trained network playing through the agent
interface); it costs more, as nothing is cached there.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence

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
    Observation,
    PlayerState,
    ScoreBreakdown,
    SheetView,
    compile_sheet,
)
from clever.sheets import ANY, CHOICE, MARK, NUMBER, Bonus, Sheet

MAX_PLAYERS = 4
PARTS = (GIFTS, ACTIVE, PASSIVE, SOLO_PASSIVE)
LOCATIONS = (POOL, FIELD, PLATTER)
DECISIONS = (DecisionKind.ACTIVE_PICK, DecisionKind.PASSIVE_PICK, DecisionKind.EXTRA_DIE, DecisionKind.BONUS)
DECISION_SLOT = {kind: i for i, kind in enumerate(DECISIONS)} | {DecisionKind.RETURN: 0}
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
        decision = game.decision
        out = self._global(
            seat,
            game.n,
            game.round,
            game.rounds,
            game.part,
            game.roll_number,
            decision.kind if decision is not None and seat in decision.seats else None,
            game.active,
            game.extra_used[seat],
            game.values,
            game.location,
            game.bonus,
        )
        n = game.n
        for offset in range(MAX_PLAYERS):
            out.extend(self._seat(game.players[(seat + offset) % n]) if offset < n else self._absent)
        return out

    def encode_observation(self, obs: Observation) -> list[float]:
        """The same vector as :meth:`encode`, from the observation of the seat."""
        out = self._global(
            obs.seat,
            obs.players,
            obs.round,
            obs.rounds,
            obs.part,
            obs.roll,
            obs.decision,
            obs.active,
            obs.extra_used,
            {die: value for die, (value, _) in obs.dice.items()},
            {die: where for die, (_, where) in obs.dice.items()},
            obs.bonus,
        )
        for offset in range(MAX_PLAYERS):
            out.extend(self._view(obs.sheets[offset]) if offset < obs.players else self._absent)
        return out

    def _global(
        self,
        seat: int,
        n: int,
        round_: int,
        rounds: int,
        part: str,
        roll: int,
        deciding: DecisionKind | None,
        active: int | None,
        extra: Collection[str],
        values: Mapping[str, int],
        location: Mapping[str, str],
        bonus: Bonus | None,
    ) -> list[float]:
        """The global block; ``deciding`` is the open decision's kind if the observer takes part in it."""
        v = [0.0] * self.global_size
        v[n - 1] = 1.0
        i = MAX_PLAYERS
        if round_:
            v[i + round_ - 1] = 1.0
        i += self.max_rounds
        v[i] = (rounds - round_) / self.max_rounds
        i += 1
        v[i + PARTS.index(part)] = 1.0
        i += len(PARTS)
        v[i + roll] = 1.0
        i += ROLLS
        if deciding is not None:
            v[i + DECISION_SLOT[deciding]] = 1.0
        i += len(DECISIONS)
        on_turn = part in (ACTIVE, PASSIVE) and active is not None
        v[i + ((active - seat) % n if on_turn and active is not None else MAX_PLAYERS)] = 1.0
        i += MAX_PLAYERS + 1
        for die in self.dice:
            value = values[die]
            if value:
                v[i + value - 1] = 1.0
            v[i + 6 + LOCATIONS.index(location[die])] = 1.0
            if die in extra:
                v[i + 9] = 1.0
            i += 10
        if bonus is not None:
            options = bonus.options if bonus.kind == CHOICE else (bonus,)
            v[i] = 1.0
            for option in options:
                if option.kind == MARK:
                    v[i + 1] = 1.0
                elif option.kind == NUMBER and option.value is not None:
                    v[i + 2] = 1.0
                    v[i + 3] = max(v[i + 3], option.value / 6.0)
                elif option.kind == ANY:
                    v[i + 1] = v[i + 2] = 1.0
                for area_id in option.areas:
                    v[i + 4 + self.area_ids.index(area_id)] = 1.0
        return v

    def _seat(self, player: PlayerState) -> tuple[float, ...]:
        cached = player.encoded
        if cached is not None and cached[0] == player.version and cached[1] == self.name:
            return cached[2]
        result = self._block(player.areas, player.score(self.areas), player.foxes, player.available, player.earned)
        player.encoded = (player.version, self.name, result)
        return result

    def _view(self, view: SheetView) -> tuple[float, ...]:
        return self._block(view.areas, view.score, view.foxes, view.available, view.actions_earned)

    def _block(
        self,
        areas: Mapping[str, Sequence[int]],
        score: ScoreBreakdown,
        foxes: int,
        available: Callable[[str], int],
        earned: Mapping[str, int],
    ) -> tuple[float, ...]:
        """One seat's block from its sheet."""
        block = [1.0]
        features = self._features
        if len(features) > FEATURE_CACHE:
            features.clear()
        for area_id, area in self.areas.items():
            key = (area_id, tuple(areas[area_id]))
            cached_features = features.get(key)
            if cached_features is None:
                cached_features = features[key] = area.features(list(key[1]))
            block.extend(cached_features)
        block.extend(score.areas[area_id] / POINTS_SCALE for area_id in self.area_ids)
        block.append(foxes / 5.0)
        block.append(score.fox_points / POINTS_SCALE)
        for action, length in self.tracks.items():
            block.append(available(action) / length)
            block.append(earned[action] / length)
        block.append(score.total / TOTAL_SCALE)
        return tuple(block)


ENCODERS: dict[str, type[FlatEncoder]] = {FlatEncoder.name: FlatEncoder}


def build_encoder(name: str, sheet: Sheet) -> FlatEncoder:
    """An encoder by name for a variant."""
    try:
        return ENCODERS[name](sheet)
    except KeyError:
        raise ValueError(f'unknown encoder {name!r}; known: {", ".join(ENCODERS)}') from None
