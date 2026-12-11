"""What happens in a game, as structured events (kept when a game is created with ``log=True``).

Every roll, entry, fox, action and lost bonus is one :class:`Event`, in the order the rules resolve
them, so a user interface can replay a turn step by step (a bonus chain is a run of ``enter``
events). :func:`describe` turns an event into the line of the text transcript (``Game.log``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from clever.areas import Area

ROUND = 'round'  # a round starts: round
TURN = 'turn'  # a seat starts its active turn (solo: also its passive turn): part
ROLL = 'roll'  # dice rolled: dice ([die, value] in landing order)
REROLL = 'reroll'  # the active player spends a reroll
ENTER = 'enter'  # a field filled: area, field, value (None = an X), die and face (None = a bonus)
FOX = 'fox'  # a fox: foxes (the count now)
UNLOCK = 'unlock'  # an action slot: action, unlocked (False: the track was full)
LOST = 'lost'  # a bonus (or gift) that fits nowhere: bonus (its code), gift
SKIP = 'skip'  # no die used: active (True when it was a roll of the active player)
EXTRA_DIE = 'extra_die'  # an extra-die action spent (the entry follows)
RETURN = 'return'  # the active player brings a die back from the platter: die
TRACK_BONUS = 'track_bonus'  # an action track's last slot earns its bonus: action, bonus (its code)
END = 'end'  # the game is over: totals


class Event(NamedTuple):
    """One thing that happened: its kind, the seat it happened to (``None``: the table), details."""

    kind: str
    seat: int | None
    data: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {'kind': self.kind, 'seat': self.seat, **self.data}


def describe(event: Event, areas: Mapping[str, Area]) -> str:
    """The transcript line of an event (the areas name the fields)."""
    kind, seat, d = event
    if kind == ROUND:
        return f'Round {d["round"]}'
    if kind == TURN:
        return f' P{seat} is ' + ('active' if d['part'] == 'active' else 'passive')
    if kind == ROLL:
        return '  rolls ' + ' '.join(f'{die} {value}' for die, value in d['dice'])
    if kind == ENTER:
        what = 'X' if d['value'] is None else str(d['value'])
        source = 'bonus' if d['die'] is None else f'{d["die"]} {d["face"]}'
        return f'  P{seat}: {source} -> {what} in {d["area"]} {areas[d["area"]].field_label(d["field"])}'
    if kind == FOX:
        return f'  P{seat}: fox ({d["foxes"]})'
    if kind == UNLOCK:
        return f'  P{seat}: {d["action"]} action' + ('' if d['unlocked'] else ' (track full, lost)')
    if kind == LOST:
        return f'  P{seat}: ' + ('gift' if d['gift'] else 'bonus') + f' {d["bonus"]} cannot be used and is lost'
    if kind == REROLL:
        return f'  P{seat}: reroll'
    if kind == SKIP:
        return f'  P{seat}: no die' + (' for this roll' if d['active'] else '')
    if kind == EXTRA_DIE:
        return f'  P{seat}: extra die'
    if kind == RETURN:
        return f'  P{seat}: returns the {d["die"]} die from the platter'
    if kind == TRACK_BONUS:
        return f'  P{seat}: the {d["action"]} track is full: {d["bonus"]}'
    if kind == END:
        return 'Game over: ' + ', '.join(f'P{s} {total}' for s, total in enumerate(d['totals']))
    raise ValueError(f'unknown event kind {kind!r}')
