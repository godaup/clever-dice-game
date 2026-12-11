"""Area kinds: the behaviour behind a colour area.

Every kind answers the same hooks (:class:`Area`: ``accepts``, ``die_value``, ``entries``,
``apply``, ``score``) and is registered by name in :data:`AREA_KINDS`, so a sheet's JSON picks its
areas' kinds and the engine never type-switches on a concrete kind. A new mechanic is a new kind.
"""

from clever.areas.base import (
    BLANK_SLOT,
    BONUS_SLOT,
    CIRCLE,
    CROSS,
    EMPTY,
    FIELD_SLOT,
    NOTE_SLOT,
    POINTS_SLOT,
    STRUCK,
    Area,
    Slot,
    State,
)
from clever.areas.chain import ChainArea
from clever.areas.grid import GridArea
from clever.areas.regions import RegionsArea
from clever.areas.track import TrackArea
from clever.sheets import AreaSpec, Sheet, SheetError

AREA_KINDS: dict[str, type[Area]] = {
    'grid': GridArea,
    'track': TrackArea,
    'chain': ChainArea,
    'regions': RegionsArea,
}


def build_area(spec: AreaSpec, wild: str) -> Area:
    """Build the behaviour object for one area spec."""
    try:
        kind = AREA_KINDS[spec.kind]
    except KeyError:
        raise SheetError(f'area {spec.id!r}: unknown kind {spec.kind!r}; known: {", ".join(AREA_KINDS)}') from None
    return kind(spec, wild)


def build_areas(sheet: Sheet) -> dict[str, Area]:
    """The areas of a sheet by id, in sheet order."""
    return {spec.id: build_area(spec, sheet.wild) for spec in sheet.areas}


__all__ = [
    'AREA_KINDS',
    'BLANK_SLOT',
    'BONUS_SLOT',
    'CIRCLE',
    'CROSS',
    'EMPTY',
    'FIELD_SLOT',
    'NOTE_SLOT',
    'POINTS_SLOT',
    'STRUCK',
    'Area',
    'ChainArea',
    'GridArea',
    'RegionsArea',
    'Slot',
    'State',
    'TrackArea',
    'build_area',
    'build_areas',
]
