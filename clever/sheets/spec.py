"""Typed sheet definitions, parsed and validated from a variant's JSON file.

A sheet is pure data: dice, round counts and gifts, action tracks, and each colour area as a
:class:`AreaSpec` whose ``kind`` names the area behaviour (``clever.areas``) and whose ``params`` are
that kind's parameters. Bonuses are written as short strings in the JSON (see :func:`parse_bonus`).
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
ACTION = 'action'  # unlock the next slot of an action track
FOX = 'fox'  # one more fox
CHOICE = 'choice'  # pick one of the options (the round-4 gift)


@dataclass(frozen=True)
class Bonus:
    """A bonus printed on the sheet.

    ``areas`` lists the areas a ``mark`` / ``number`` bonus may go to (several for the black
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
        """The bonus in the JSON notation, e.g. ``X:blue``, ``6:orange|purple``, ``fox``."""
        if self.kind == MARK:
            return 'X:' + '|'.join(self.areas)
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
    actions: dict[str, int] = field(compare=False, hash=False)
    areas: tuple[AreaSpec, ...]
    rules: Rules = Rules()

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
        for area in self.areas:
            found.extend(_area_bonuses(area))
        expanded: list[Bonus] = []
        for bonus in found:
            expanded.extend(bonus.options if bonus.kind == CHOICE else (bonus,))
        return expanded


def _area_bonuses(area: AreaSpec) -> list[Bonus]:
    """The bonuses inside an area's parameters (parsed already by :func:`parse_sheet`)."""
    params = area.params
    found: list[Bonus] = []
    for key in ('row_bonuses', 'column_bonuses'):
        found.extend(b for b in params.get(key, ()) if b is not None)
    found.extend(line['bonus'] for line in params.get('lines', ()) if line.get('bonus') is not None)
    found.extend(f['bonus'] for f in params.get('fields', ()) if f.get('bonus') is not None)
    return found


def _parse_area(spec: dict[str, Any]) -> AreaSpec:
    try:
        area_id, kind, dice = spec['id'], spec['kind'], spec['dice']
    except KeyError as missing:
        raise SheetError(f'area {spec.get("id", "?")!r} lacks {missing}') from None
    params = {k: v for k, v in spec.items() if k not in ('id', 'kind', 'dice')}
    for key in ('row_bonuses', 'column_bonuses'):
        if key in params:
            params[key] = [None if b is None else parse_bonus(b) for b in params[key]]
    if 'lines' in params:
        params['lines'] = [
            {**line, 'bonus': parse_bonus(line['bonus']) if line.get('bonus') is not None else None}
            for line in params['lines']
        ]
    if 'fields' in params:
        params['fields'] = [
            {**f, 'bonus': parse_bonus(f['bonus']) if f.get('bonus') is not None else None} for f in params['fields']
        ]
    return AreaSpec(id=area_id, kind=kind, dice=tuple(dice), params=params)


def parse_sheet(data: dict[str, Any]) -> Sheet:
    """Build a :class:`Sheet` from its JSON data and check its cross-references."""
    try:
        sheet = Sheet(
            id=data['id'],
            name=data['name'],
            dice=tuple(data['dice']),
            wild=data['wild'],
            rounds={int(k): int(v) for k, v in data['rounds'].items()},
            gifts={int(k): tuple(parse_bonus(b) for b in v) for k, v in data.get('gifts', {}).items()},
            actions={str(k): int(v) for k, v in data['actions'].items()},
            areas=tuple(_parse_area(a) for a in data['areas']),
            rules=Rules(**data.get('rules', {})),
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
        if bonus.kind in (MARK, NUMBER):
            for area_id in bonus.areas:
                if area_id not in ids:
                    raise SheetError(f'bonus {bonus.code!r} refers to unknown area {area_id!r}')
        elif bonus.kind == ACTION and bonus.action not in sheet.actions:
            raise SheetError(f'bonus {bonus.code!r} is neither a known action nor a bonus')
    for players, rounds in sheet.rounds.items():
        if players < 1 or rounds < 1:
            raise SheetError(f'bad round count {players}: {rounds}')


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
