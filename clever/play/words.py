"""The game in words: bonuses, moves and events as translatable messages (:mod:`clever.i18n`).

The page, the move analysis and the coach describe the same things, so they share these. Every
function returns a :data:`~clever.i18n.Message`, which a :class:`~clever.i18n.Translator` renders in
the player's language (``english`` gives the English text).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from clever.areas import Area
from clever.engine import Action, ActionKind, DecisionKind, Game
from clever.engine.events import (
    END,
    ENTER,
    EXTRA_DIE,
    FOX,
    LOST,
    REROLL,
    RETURN,
    ROLL,
    ROUND,
    SKIP,
    TRACK_BONUS,
    TURN,
    UNLOCK,
    Event,
)
from clever.i18n import Message, alternatives, english, join, msg
from clever.sheets import ACTION, ANY, CHOICE
from clever.sheets import FOX as FOX_BONUS
from clever.sheets import MARK, NUMBER, Bonus, parse_bonus

# What an action is called: one of them, several (the track's label), and counted.
ACTION_NAMES: dict[str, tuple[str, str]] = {
    'reroll': ('a reroll', 'rerolls'),
    'extra_die': ('an extra die', 'extra dice'),
    'return': ('a return', 'returns'),
}
ACTION_COUNTS: dict[str, tuple[str, str]] = {
    'reroll': ('{n} reroll', '{n} rerolls'),
    'extra_die': ('{n} extra die', '{n} extra dice'),
    'return': ('{n} return', '{n} returns'),
}


def action_name(action: str, plural: bool = False) -> str:
    """An action's English name (a catalog key): ``a reroll``, ``rerolls``."""
    names = ACTION_NAMES.get(action)
    if names is None:
        return action.replace('_', ' ') + ('s' if plural else '')
    return names[1] if plural else names[0]


def action_count(action: str, n: int) -> Message:
    """A number of actions: ``1 reroll``, ``3 extra dice``."""
    one, many = ACTION_COUNTS.get(action, ('{n} ' + action.replace('_', ' '), '{n} ' + action.replace('_', ' ')))
    return msg(one if n == 1 else many, n=n)


def bonus_message(bonus: Bonus) -> Message:
    """A bonus in words: ``an X in yellow, blue or green``, ``a 4 in orange``, ``a fox``, ``a reroll``."""
    if bonus.kind == CHOICE:
        return join([bonus_message(option) for option in bonus.options], msg(' or '))
    if bonus.kind in (MARK, NUMBER, ANY):
        where = alternatives([msg(area, 'area') for area in bonus.areas])
        if bonus.kind == MARK:
            return msg('an X in {areas}', areas=where)
        if bonus.kind == ANY:
            return msg('any number in {areas}', areas=where)
        article = 'an {n} in {areas}' if bonus.value in (8, 11, 18) else 'a {n} in {areas}'
        return msg(article, n=bonus.value, areas=where)
    if bonus.kind == FOX_BONUS:
        return msg('a fox')
    if bonus.kind == ACTION and bonus.action is not None:
        return msg(action_name(bonus.action))
    return msg(bonus.code)  # pragma: no cover - every kind is handled above


def bonus_text(bonus: Bonus) -> str:
    """A bonus in English words (:func:`bonus_message`)."""
    return english(bonus_message(bonus))


def field_message(areas: Mapping[str, Area], area: str, field: int) -> Message:
    """A field with its area: ``yellow 3 (row 1, column 1)``."""
    return msg('{area} {field}', area=msg(area, 'area'), field=areas[area].field_message(field))


def die_message(die: str, face: int, value: int | None = None) -> Message:
    """A die and what it shows: ``white 5``, or ``blue 3 (= 8)`` where it counts as a sum."""
    if value is None or value == face:
        return msg('{die} {face}', die=msg(die, 'die'), face=face)
    return msg('{die} {face} (= {value})', die=msg(die, 'die'), face=face, value=value)


def move_message(game: Game, seat: int, action: Action) -> Message:
    """One of the open decision's moves in words, as the game stands: ``white 5 → yellow 5 (row 2, ...)``."""
    if action.kind is ActionKind.PICK:
        assert action.die is not None and action.area is not None and action.field is not None
        value = game.areas[action.area].die_value(action.die, game.values)
        return msg(
            '{die} → {field}',
            die=die_message(action.die, game.values[action.die], value),
            field=field_message(game.areas, action.area, action.field),
        )
    if action.kind is ActionKind.PLACE:
        assert action.area is not None and action.field is not None
        bonus = game.bonus
        if bonus is not None and bonus.kind == CHOICE:  # the option that goes to this area
            bonus = next((o for o in bonus.options if action.area in o.areas), bonus)
        where = field_message(game.areas, action.area, action.field)
        if action.value is not None:  # a number of the player's choice
            return msg(
                'a {n} → {field}' if action.value not in (8, 11) else 'an {n} → {field}', n=action.value, field=where
            )
        what = bonus_message(bonus) if bonus is not None else msg('bonus')
        return msg('{bonus} → {field}', bonus=what, field=where)
    if action.kind is ActionKind.REROLL:
        left = game.players[seat].available('reroll')
        return msg('Reroll the dice still in play ({n} left)', n=left)
    if action.kind is ActionKind.RETURN:
        assert action.die is not None
        left = game.players[seat].available('return')
        return msg(
            'Bring back {die} from the platter to roll it ({n} left)',
            die=die_message(action.die, game.values[action.die]),
            n=left,
        )
    if action.kind is ActionKind.SKIP:
        if game.decision is not None and game.decision.kind is DecisionKind.RETURN:
            return msg('Bring back no die')
        return msg('Use no die')
    return msg('Take no more extra dice')


def event_message(event: Event, areas: Mapping[str, Area], names: Sequence[str]) -> Message:
    """An event in words; ``names`` are the players' names (plain text, never translated)."""
    kind, seat, d = event
    name = names[seat] if seat is not None else ''
    if kind == ROUND:
        return msg('Round {n}', n=d['round'])
    if kind == TURN:
        return msg('{name}: active turn' if d['part'] == 'active' else '{name}: passive turn', name=name)
    if kind == ROLL:
        return msg('Roll: {dice}', dice=join([die_message(die, value) for die, value in d['dice']]))
    if kind == ENTER:
        where = field_message(areas, d['area'], d['field'])
        what = 'X' if d['value'] is None else str(d['value'])
        if d['die'] is None:
            return msg('{name}: bonus → {what} in {field}', name=name, what=what, field=where)
        die = die_message(d['die'], d['face'])
        return msg('{name}: {die} → {what} in {field}', name=name, die=die, what=what, field=where)
    if kind == FOX:
        return msg('{name}: a fox ({n})', name=name, n=d['foxes'])
    if kind == UNLOCK:
        action = msg(action_name(d['action']))
        if d['unlocked']:
            return msg('{name}: {action}', name=name, action=action)
        return msg('{name}: {action} lost (the track is full)', name=name, action=action)
    if kind == LOST:
        bonus = bonus_message(parse_bonus(d['bonus']))
        template = '{name}: the gift {bonus} fits nowhere' if d['gift'] else '{name}: the bonus {bonus} fits nowhere'
        return msg(template, name=name, bonus=bonus)
    if kind == REROLL:
        return msg('{name}: reroll', name=name)
    if kind == SKIP:
        return msg('{name}: no die', name=name)
    if kind == EXTRA_DIE:
        return msg('{name}: extra die', name=name)
    if kind == RETURN:
        return msg('{name}: brings back the {die} die', name=name, die=msg(d['die'], 'die'))
    if kind == TRACK_BONUS:
        bonus = bonus_message(parse_bonus(d['bonus']))
        return msg(
            '{name}: the {action} track is full: {bonus}',
            name=name,
            action=msg(action_name(d['action'], True)),
            bonus=bonus,
        )
    if kind == END:
        totals = [msg('{name} {total}', name=names[s], total=total) for s, total in enumerate(d['totals'])]
        return msg('Game over: {totals}', totals=join(totals))
    raise ValueError(f'unknown event kind {kind!r}')
