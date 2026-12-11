"""Typed sheet definitions, parsed and validated from a variant's JSON file.

A sheet is pure data: dice, round counts and gifts, action tracks, and each colour area as a
:class:`AreaSpec` whose ``kind`` names the area behaviour (``clever.areas``) and whose ``params`` are
that kind's parameters. Bonuses are written as short strings in the JSON (see :func:`parse_bonus`);
inside an area's parameters, every value under a key ``bonus`` or a key ending in ``bonuses`` (a list,
or an object such as ``value_bonuses``) is a bonus, so new area kinds need no changes here.

An action track is ``"reroll": 7`` (its number of slots) or ``"reroll": {"slots": 7, "bonus": "fox"}``,
whose bonus is earned when the last slot is unlocked (:attr:`Sheet.track_bonuses`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any


class SheetError(ValueError):
    """A sheet file is malformed or refers to something that does not exist."""


# Bonus kinds.
MARK = 'mark'  # an X: mark a field in one of the areas (any free field / the next field)
NUMBER = 'number'  # enter a fixed number in one of the areas
ANY = 'any'  # enter a number of the player's choice (1-6) in one of the areas, as if rolled
ACTION = 'action'  # unlock the next slot of an action track
FOX = 'fox'  # one more fox
CHOICE = 'choice'  # pick one of the options (the round-4 gift)


@dataclass(frozen=True)
class Bonus:
    """A bonus printed on the sheet.

    ``areas`` lists the areas a ``mark`` / ``number`` / ``any`` bonus may go to (several for the black
    bonuses), ``value`` is the number of a ``number`` bonus, ``action`` the track a bonus unlocks,
    and ``options`` the alternatives of a ``choice``.
    """

    kind: str
    areas: tuple[str, ...] = ()
    value: int | None = None
    action: str | None = None
    options: tuple[Bonus, ...] = ()

    @property
    def code(self) -> str:
        """The bonus in the JSON notation, e.g. ``X:blue``, ``6:orange|purple``, ``?:green``, ``fox``."""
        if self.kind == MARK:
            return 'X:' + '|'.join(self.areas)
        if self.kind == ANY:
            return '?:' + '|'.join(self.areas)
        if self.kind == NUMBER:
            return f'{self.value}:' + '|'.join(self.areas)
        if self.kind == ACTION:
            return str(self.action)
        if self.kind == FOX:
            return FOX
        return ' or '.join(option.code for option in self.options)

    def __str__(self) -> str:
        return self.code


def parse_bonus(spec: Any) -> Bonus:
    """Parse a bonus from its JSON notation.

    * ``"fox"``: a fox.
    * ``"X:<area>"`` / ``"X:<area>|<area>|..."``: mark a field in (one of) the area(s).
    * ``"<n>:<area>"`` / ``"<n>:<area>|..."``: enter the number *n* in (one of) the area(s).
    * ``"?:<area>"`` / ``"?:<area>|..."``: enter a number of one's choice in (one of) the area(s).
    * any other string: unlock that action (validated against the sheet's action tracks).
    * a list of the above: a choice between them.
    """
    if isinstance(spec, list):
        if len(spec) < 2:
            raise SheetError(f'a bonus choice needs at least two options: {spec!r}')
        return Bonus(CHOICE, options=tuple(parse_bonus(option) for option in spec))
    if not isinstance(spec, str) or not spec:
        raise SheetError(f'bad bonus: {spec!r}')
    if spec == FOX:
        return Bonus(FOX)
    if ':' in spec:
        head, _, tail = spec.partition(':')
        areas = tuple(tail.split('|'))
        if not all(areas):
            raise SheetError(f'bad bonus areas: {spec!r}')
        if head == 'X':
            return Bonus(MARK, areas=areas)
        if head == '?':
            return Bonus(ANY, areas=areas)
        if head.isdigit() and 1 <= int(head) <= 6:
            return Bonus(NUMBER, areas=areas, value=int(head))
        raise SheetError(f'bad bonus: {spec!r}')
    return Bonus(ACTION, action=spec)


@dataclass(frozen=True)
class AreaSpec:
    """One colour area: its id, behaviour kind, the coloured dice it takes, and kind parameters."""

    id: str
    kind: str
    dice: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class Rules:
    """Rule flags that differ between the games of the series."""

    voluntary_skip: bool = False  # the active player may skip a roll although a die is usable
    passive_decline: bool = False  # a passive player may decline a usable platter die


@dataclass(frozen=True)
class Sheet:
    """A complete score sheet: everything a variant's game needs besides the area behaviours."""

    id: str
    name: str
    dice: tuple[str, ...]
    wild: str
    rounds: dict[int, int] = field(compare=False, hash=False)
    gifts: dict[int, tuple[Bonus, ...]] = field(compare=False, hash=False)
    actions: dict[str, int] = field(compare=False, hash=False)  # action track -> its number of slots
    areas: tuple[AreaSpec, ...]
    rules: Rules = Rules()
    track_bonuses: dict[str, Bonus] = field(default_factory=dict, compare=False, hash=False)  # on the last slot

    def rounds_for(self, players: int) -> int:
        """The number of rounds for a player count."""
        try:
            return self.rounds[players]
        except KeyError:
            raise ValueError(
                f'{self.name} is for {min(self.rounds)}-{max(self.rounds)} players, not {players}'
            ) from None

    def area(self, area_id: str) -> AreaSpec:
        for area in self.areas:
            if area.id == area_id:
                return area
        raise KeyError(area_id)

    def bonuses(self) -> list[Bonus]:
        """Every bonus printed on the sheet (areas and round gifts), choices expanded."""
        found: list[Bonus] = []
        for gifts in self.gifts.values():
            found.extend(gifts)
        found.extend(self.track_bonuses.values())
        for area in self.areas:
            found.extend(_area_bonuses(area))
        expanded: list[Bonus] = []
        for bonus in found:
            expanded.extend(bonus.options if bonus.kind == CHOICE else (bonus,))
        return expanded


def _area_bonuses(area: AreaSpec) -> list[Bonus]:
    """The bonuses inside an area's parameters (parsed already by :func:`parse_sheet`)."""
    found: list[Bonus] = []

    def walk(value: Any) -> None:
        if isinstance(value, Bonus):
            found.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(area.params)
    return found


def _parse_bonuses(value: Any, key: str = '') -> Any:
    """Parse the bonuses in an area's parameters.

    The value of a ``bonus`` key is one bonus (a list of strings is a choice); the value of a key ending
    in ``bonuses`` holds several, as a list or an object (``null`` for none). Everything else is
    searched for such keys.
    """
    if key == 'bonus':
        return None if value is None else parse_bonus(value)
    if key.endswith('bonuses'):
        if isinstance(value, dict):
            return {k: None if v is None else parse_bonus(v) for k, v in value.items()}
        if isinstance(value, list):
            return [None if v is None else parse_bonus(v) for v in value]
        raise SheetError(f'{key} must be a list or an object of bonuses: {value!r}')
    if isinstance(value, dict):
        return {k: _parse_bonuses(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_parse_bonuses(v) for v in value]
    return value


def _parse_area(spec: dict[str, Any]) -> AreaSpec:
    try:
        area_id, kind, dice = spec['id'], spec['kind'], spec['dice']
    except KeyError as missing:
        raise SheetError(f'area {spec.get("id", "?")!r} lacks {missing}') from None
    params = {k: v for k, v in spec.items() if k not in ('id', 'kind', 'dice')}
    return AreaSpec(id=area_id, kind=kind, dice=tuple(dice), params=_parse_bonuses(params))


def _tracks(data: dict[str, Any]) -> tuple[dict[str, int], dict[str, Bonus]]:
    """The action tracks' lengths, and the bonuses at the end of those that have one."""
    slots: dict[str, int] = {}
    bonuses: dict[str, Bonus] = {}
    for name, track in data.items():
        if isinstance(track, dict):
            slots[str(name)] = int(track['slots'])
            if track.get('bonus') is not None:
                bonuses[str(name)] = parse_bonus(track['bonus'])
        else:
            slots[str(name)] = int(track)
    return slots, bonuses


def parse_sheet(data: dict[str, Any]) -> Sheet:
    """Build a :class:`Sheet` from its JSON data and check its cross-references."""
    try:
        actions, track_bonuses = _tracks(data['actions'])
        sheet = Sheet(
            id=data['id'],
            name=data['name'],
            dice=tuple(data['dice']),
            wild=data['wild'],
            rounds={int(k): int(v) for k, v in data['rounds'].items()},
            gifts={int(k): tuple(parse_bonus(b) for b in v) for k, v in data.get('gifts', {}).items()},
            actions=actions,
            areas=tuple(_parse_area(a) for a in data['areas']),
            rules=Rules(**data.get('rules', {})),
            track_bonuses=track_bonuses,
        )
    except KeyError as missing:
        raise SheetError(f'sheet lacks {missing}') from None
    except TypeError as error:
        raise SheetError(f'bad sheet rules: {error}') from None
    _check(sheet)
    return sheet


def _check(sheet: Sheet) -> None:
    if sheet.wild not in sheet.dice:
        raise SheetError(f'wild die {sheet.wild!r} is not one of the dice')
    if len(set(sheet.dice)) != len(sheet.dice):
        raise SheetError('duplicate dice colours')
    ids = [a.id for a in sheet.areas]
    if len(set(ids)) != len(ids):
        raise SheetError('duplicate area ids')
    for area in sheet.areas:
        unknown = set(area.dice) - set(sheet.dice)
        if unknown:
            raise SheetError(f'area {area.id!r} takes unknown dice {sorted(unknown)}')
        for die in area.params.get('sum', ()):
            if die not in sheet.dice:
                raise SheetError(f'area {area.id!r} sums unknown die {die!r}')
    for bonus in sheet.bonuses():
        if bonus.kind in (MARK, NUMBER, ANY):
            for area_id in bonus.areas:
                if area_id not in ids:
                    raise SheetError(f'bonus {bonus.code!r} refers to unknown area {area_id!r}')
        elif bonus.kind == ACTION and bonus.action not in sheet.actions:
            raise SheetError(f'bonus {bonus.code!r} is neither a known action nor a bonus')
    for players, rounds in sheet.rounds.items():
        if players < 1 or rounds < 1:
            raise SheetError(f'bad round count {players}: {rounds}')
    for action, slots in sheet.actions.items():
        if slots < 1:
            raise SheetError(f'action track {action!r} needs at least one slot')


@lru_cache(maxsize=None)
def load_sheet(sheet_id: str = 'ganz_schoen_clever') -> Sheet:
    """Load a bundled sheet by id (the JSON file's stem under ``clever/sheets/data``)."""
    path = resources.files('clever.sheets').joinpath('data', f'{sheet_id}.json')
    if not path.is_file():
        raise SheetError(f'unknown sheet {sheet_id!r}; bundled: {", ".join(bundled_sheets())}')
    return parse_sheet(json.loads(path.read_text(encoding='utf-8')))


def bundled_sheets() -> list[str]:
    """The ids of the bundled sheets."""
    folder = resources.files('clever.sheets').joinpath('data')
    return sorted(p.name[: -len('.json')] for p in folder.iterdir() if p.name.endswith('.json'))
