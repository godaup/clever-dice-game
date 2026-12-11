"""Actions, decision kinds and decision points."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any


class ActionKind(enum.Enum):
    PICK = 'pick'  # use a die: put its number (or X) into a field
    PLACE = 'place'  # place a bonus (an X or a number) into a field
    REROLL = 'reroll'  # active player: spend a reroll action on the dice just rolled
    SKIP = 'skip'  # use no die for this roll / this passive turn / return no die
    STOP = 'stop'  # take no (more) extra dice
    RETURN = 'return'  # active player, before a roll: bring a die back from the platter


class DecisionKind(enum.Enum):
    ACTIVE_PICK = 'active_pick'  # the active player, after each roll
    PASSIVE_PICK = 'passive_pick'  # every passive player at once
    EXTRA_DIE = 'extra_die'  # at the end of one's own turn part
    BONUS = 'bonus'  # where a bonus goes (also the round-4 gift)
    RETURN = 'return'  # the active player before a roll: bring a die back from the platter, or not


@dataclass(frozen=True)
class Action:
    """One move. ``die`` is the die used (picks, returns), ``area``/``field`` the target field.

    ``value`` is the number a placement enters when the player chooses it (a ``?`` bonus); other
    placements enter the bonus's own number.
    """

    kind: ActionKind
    die: str | None = None
    area: str | None = None
    field: int | None = None
    value: int | None = None

    @staticmethod
    def pick(die: str, area: str, field: int) -> Action:
        return Action(ActionKind.PICK, die, area, field)

    @staticmethod
    def place(area: str, field: int, value: int | None = None) -> Action:
        return Action(ActionKind.PLACE, None, area, field, value)

    @staticmethod
    def return_die(die: str) -> Action:
        return Action(ActionKind.RETURN, die)

    def encode(self) -> list[Any]:
        """Compact JSON form: ``["pick", die, area, field]``, ``["place", area, field]``, ``["reroll"]``, ...

        A placement that names its number adds it: ``["place", area, field, value]``; a return is
        ``["return", die]``.
        """
        if self.kind is ActionKind.PICK:
            return [self.kind.value, self.die, self.area, self.field]
        if self.kind is ActionKind.PLACE:
            if self.value is not None:
                return [self.kind.value, self.area, self.field, self.value]
            return [self.kind.value, self.area, self.field]
        if self.kind is ActionKind.RETURN:
            return [self.kind.value, self.die]
        return [self.kind.value]

    @staticmethod
    def decode(data: list[Any]) -> Action:
        kind = ActionKind(data[0])
        if kind is ActionKind.PICK:
            return Action.pick(data[1], data[2], int(data[3]))
        if kind is ActionKind.PLACE:
            return Action.place(data[1], int(data[2]), int(data[3]) if len(data) > 3 else None)
        if kind is ActionKind.RETURN:
            return Action.return_die(data[1])
        return Action(kind)

    def __str__(self) -> str:
        if self.kind is ActionKind.PICK:
            return f'{self.die} -> {self.area} #{self.field}'
        if self.kind is ActionKind.PLACE:
            number = '' if self.value is None else f' {self.value}'
            return f'bonus{number} -> {self.area} #{self.field}'
        if self.kind is ActionKind.RETURN:
            return f'return {self.die}'
        return self.kind.value


REROLL = Action(ActionKind.REROLL)
SKIP = Action(ActionKind.SKIP)
STOP = Action(ActionKind.STOP)


@dataclass(frozen=True)
class DecisionPoint:
    """A decision the game waits for: its kind and the seats that decide (several = simultaneous)."""

    kind: DecisionKind
    seats: tuple[int, ...]
