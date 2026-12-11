"""What a seat sees when it decides: the full public state (nothing in this game is hidden).

Sheets are listed **from the observer's seat on** (own sheet first, then the next seats in turn
order), so an agent's view does not depend on where it sits; ``seat_of(i)`` maps back.

A player's :class:`SheetView` is cached until the sheet changes (``PlayerState.version``) and shared
by every observation in between, so it is read-only throughout: tuples and mapping proxies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from clever.engine.actions import Action, DecisionKind
from clever.engine.player import ScoreBreakdown
from clever.sheets import Bonus, Sheet

if TYPE_CHECKING:
    from clever.engine.game import Game, Position


@dataclass(frozen=True)
class SheetView:
    """One player's sheet: field states per area, foxes, actions and the current score."""

    seat: int
    areas: Mapping[str, tuple[int, ...]] = field(hash=False)
    foxes: int
    actions_earned: Mapping[str, int] = field(hash=False)
    actions_used: Mapping[str, int] = field(hash=False)
    score: ScoreBreakdown

    def available(self, action: str) -> int:
        """Unlocked and not yet spent (0 for a track the sheet does not have)."""
        return self.actions_earned.get(action, 0) - self.actions_used.get(action, 0)


@dataclass(frozen=True)
class Observation:
    """The state from one seat's view, with the open decision and its legal actions."""

    seat: int
    players: int
    round: int
    rounds: int
    part: str  # the part of the turn: gifts, active, passive or solo_passive (clever.engine.game)
    active: int | None  # None in the solo game's passive turn
    roll: int  # 1-3 while the active player rolls, else 0
    decision: DecisionKind | None
    legal: tuple[Action, ...]
    dice: dict[str, tuple[int, str]] = field(hash=False)  # colour -> (value, location)
    dice_fields: tuple[str, ...]
    extra_used: frozenset[str]  # dice already taken as extra dice this turn part
    sheets: tuple[SheetView, ...]  # own sheet first
    bonus: Bonus | None  # in a BONUS decision: the bonus being placed (what a place action enters)
    sheet: Sheet = field(repr=False)  # the variant
    position: Position | None = field(default=None, repr=False, compare=False)  # on request, to fork

    @property
    def own(self) -> SheetView:
        return self.sheets[0]

    def seat_of(self, index: int) -> int:
        """The seat of ``sheets[index]``."""
        return (self.seat + index) % self.players


def build_observation(game: Game, seat: int, position: bool = False) -> Observation:
    sheets = []
    for offset in range(game.n):
        s = (seat + offset) % game.n
        player = game.players[s]
        cached = player.view
        if cached is not None and cached[0] == player.version:
            sheets.append(cached[1])
            continue
        view = SheetView(
            seat=s,
            areas=MappingProxyType({area_id: tuple(state) for area_id, state in player.areas.items()}),
            foxes=player.foxes,
            actions_earned=MappingProxyType(dict(player.earned)),
            actions_used=MappingProxyType(dict(player.used)),
            score=player.score(game.areas),
        )
        player.view = (player.version, view)
        sheets.append(view)
    decision = game.decision
    return Observation(
        seat=seat,
        players=game.n,
        round=game.round,
        rounds=game.rounds,
        part=game.part,
        active=game.active,
        roll=game.roll_number,
        decision=decision.kind if decision is not None and seat in decision.seats else None,
        legal=tuple(game.legal.get(seat, ())),
        dice={die: (game.values[die], game.location[die]) for die in game.sheet.dice},
        dice_fields=tuple(game.dice_fields),
        extra_used=frozenset(game.extra_used[seat]),
        sheets=tuple(sheets),
        bonus=game.bonus if decision is not None and decision.kind is DecisionKind.BONUS else None,
        sheet=game.sheet,
        position=game.position() if position and decision is not None else None,
    )
