"""A fixed, discrete action space per variant, derived from its sheet.

A policy network needs an output of constant size, and action ``i`` must mean the same in every
state. The base game's 395 actions:

* ``pick``: one per die and field, die-major (6 dice × 56 fields = 336), whether or not the area
  takes that die (those indices are never legal);
* ``place``: one per field (56), for bonuses and gifts;
* the controls ``reroll``, ``skip`` and ``stop``.

Sheets with more mechanics append (so the base layout never moves): a placement per field and number
for the areas that keep numbers, when the sheet has ``?`` bonuses (the player names the number), and
a ``return`` per die, when it has a return track.

Fields are numbered through the areas in sheet order. The action objects are the engine's own
interned ones (:class:`~clever.engine.CompiledSheet`), so :meth:`ActionSpace.to_action` returns
exactly the objects in a game's legal lists.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from clever.engine import REROLL, SKIP, STOP, Action, ActionKind, compile_sheet
from clever.engine.game import RETURN_ACTION
from clever.sheets import ANY, Sheet

CONTROLS: tuple[Action, ...] = (REROLL, SKIP, STOP)


class ActionSpace:
    """Maps a variant's actions to ``range(n)`` and back; see the module docstring for the layout."""

    def __init__(self, sheet: Sheet) -> None:
        compiled = compile_sheet(sheet)
        self.sheet_id = sheet.id
        self.dice: tuple[str, ...] = tuple(sheet.dice)
        self.fields: tuple[tuple[str, int], ...] = tuple(
            (area_id, f) for area_id, area in compiled.areas.items() for f in range(area.size)
        )
        n_fields = len(self.fields)
        self._area_start: dict[str, int] = {}
        for i, (area_id, _) in enumerate(self.fields):
            self._area_start.setdefault(area_id, i)
        self._die_start = {die: d * n_fields for d, die in enumerate(self.dice)}
        self.place_start = len(self.dice) * n_fields
        self.control_start = self.place_start + n_fields
        self._control = {action.kind: self.control_start + i for i, action in enumerate(CONTROLS)}

        interned: dict[tuple[str, str], list[Action]] = {
            (die, area_id): table for die in self.dice for area_id, _, table in compiled.routes[die]
        }
        actions: list[Action] = []
        for die in self.dice:
            for area_id, f in self.fields:
                table = interned.get((die, area_id))
                actions.append(table[f] if table is not None else Action.pick(die, area_id, f))
        actions.extend(compiled.place_actions[area_id][f] for area_id, f in self.fields)
        actions.extend(CONTROLS)
        self._valued: dict[tuple[str, int, int], int] = {}
        if any(bonus.kind == ANY for bonus in sheet.bonuses()):
            for area_id, f in self.fields:
                numbers = compiled.value_places.get(area_id)
                for value, action in (numbers[f] if numbers is not None else {}).items():
                    self._valued[(area_id, f, value)] = len(actions)
                    actions.append(action)
        self._returns: dict[str, int] = {}
        if RETURN_ACTION in sheet.actions:
            for die in self.dice:
                self._returns[die] = len(actions)
                actions.append(compiled.return_actions[die])
        self.n = len(actions)
        self.actions: tuple[Action, ...] = tuple(actions)

    def index(self, action: Action) -> int:
        """The index of an action of this variant."""
        kind = action.kind
        if kind is ActionKind.PICK:
            assert action.die is not None and action.area is not None and action.field is not None
            return self._die_start[action.die] + self._area_start[action.area] + action.field
        if kind is ActionKind.PLACE:
            assert action.area is not None and action.field is not None
            if action.value is not None:
                return self._valued[(action.area, action.field, action.value)]
            return self.place_start + self._area_start[action.area] + action.field
        if kind is ActionKind.RETURN:
            assert action.die is not None
            return self._returns[action.die]
        return self._control[kind]

    def to_action(self, index: int, legal: Sequence[Action] | None = None) -> Action:
        """The action an index stands for; with ``legal``, a ``ValueError`` unless it is among them."""
        if not 0 <= index < self.n:
            raise ValueError(f'action index {index} out of range(0, {self.n})')
        action = self.actions[index]
        if legal is not None and action not in legal:
            raise ValueError(f'action {index} ({action}) is not legal here')
        return action

    def mask(self, legal: Sequence[Action]) -> list[bool]:
        """One flag per index: whether it is among the legal actions."""
        out = [False] * self.n
        for action in legal:
            out[self.index(action)] = True
        return out

    def describe(self, index: int) -> str:
        return str(self.to_action(index))

    def meta(self) -> dict[str, Any]:
        """What a checkpoint stores to check that a network fits this space."""
        return {'sheet': self.sheet_id, 'n': self.n, 'dice': list(self.dice), 'fields': [list(f) for f in self.fields]}
