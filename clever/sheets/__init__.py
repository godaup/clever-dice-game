"""Static content: score sheet definitions.

Each variant's sheet lives in ``data/<id>.json`` (dice, rounds and round gifts, action tracks, and
every colour area with its fields, values, point tables and bonus placements) and is parsed into a
typed :class:`Sheet` by :func:`load_sheet`. Content is data, not code: the behaviour of an area
comes from its kind in :mod:`clever.areas`.
"""

from clever.sheets.spec import (
    ACTION,
    ANY,
    CHOICE,
    FOX,
    MARK,
    NUMBER,
    AreaSpec,
    Bonus,
    Rules,
    Sheet,
    SheetError,
    bundled_sheets,
    load_sheet,
    parse_bonus,
    parse_sheet,
)

__all__ = [
    'ACTION',
    'ANY',
    'CHOICE',
    'FOX',
    'MARK',
    'NUMBER',
    'AreaSpec',
    'Bonus',
    'Rules',
    'Sheet',
    'SheetError',
    'bundled_sheets',
    'load_sheet',
    'parse_bonus',
    'parse_sheet',
]
