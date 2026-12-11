"""Grid areas (yellow, blue): mark a field showing the number, in any order.

The area's JSON parameters are:

* ``cells``: rows of numbers; ``null`` is no field (pre-crossed, or a symbol).
* ``row_bonuses`` / ``column_bonuses``: a bonus (or ``null``) per row / column, earned when every
  field of the line is marked.
* ``column_points``: points per complete column.
* ``lines``: further lines (``{"cells": [[r, c], ...], "bonus": ..., "points": n}``), e.g. a diagonal.
* ``count_points``: points by the number of marked fields (index = marks).
* ``marks``: ``2`` makes every field take two marks: a number is first **circled**, then (by a
  later die of that number) **crossed**. Lines are complete once all their fields are circled (their
  bonuses come then); ``count_points`` count the crossed fields. An X bonus advances any field by
  one mark.

The score is the points of the complete lines plus ``count_points[marks]`` (crossed fields).
"""

from __future__ import annotations

from dataclasses import dataclass

from clever.areas.base import BLANK_SLOT, BONUS_SLOT, CIRCLE, CROSS, EMPTY, FIELD_SLOT, POINTS_SLOT, Area, Slot, State
from clever.i18n import Message, join, msg
from clever.sheets import AreaSpec, Bonus, SheetError


@dataclass(frozen=True)
class Line:
    fields: tuple[int, ...]
    bonus: Bonus | None
    points: int


class GridArea(Area):
    """A grid whose fields are marked in any order; completed lines earn bonuses and points."""

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        super().__init__(spec, wild)
        p = spec.params
        cells: list[list[int | None]] = p['cells']
        if not cells or any(len(row) != len(cells[0]) for row in cells):
            raise SheetError(f'area {spec.id!r}: cells must be a non-empty rectangle')
        index: dict[tuple[int, int], int] = {}
        self.values: list[int] = []
        self.positions: list[tuple[int, int]] = []
        for r, row in enumerate(cells):
            for c, value in enumerate(row):
                if value is not None:
                    index[(r, c)] = len(self.values)
                    self.values.append(int(value))
                    self.positions.append((r, c))
        self.rows, self.columns = len(cells), len(cells[0])

        lines: list[Line] = []
        row_bonuses = p.get('row_bonuses') or [None] * self.rows
        column_bonuses = p.get('column_bonuses') or [None] * self.columns
        column_points = p.get('column_points') or [0] * self.columns
        if len(row_bonuses) != self.rows or len(column_bonuses) != self.columns or len(column_points) != self.columns:
            raise SheetError(f'area {spec.id!r}: one row bonus per row and one column bonus/points per column')
        for r in range(self.rows):
            if row_bonuses[r] is not None:
                lines.append(
                    Line(tuple(index[(r, c)] for c in range(self.columns) if (r, c) in index), row_bonuses[r], 0)
                )
        for c in range(self.columns):
            if column_bonuses[c] is not None or column_points[c]:
                fields = tuple(index[(r, c)] for r in range(self.rows) if (r, c) in index)
                lines.append(Line(fields, column_bonuses[c], int(column_points[c])))
        for extra in p.get('lines', ()):
            try:
                fields = tuple(index[(int(r), int(c))] for r, c in extra['cells'])
            except KeyError:
                raise SheetError(f'area {spec.id!r}: a line runs through a cell without a field') from None
            lines.append(Line(fields, extra.get('bonus'), int(extra.get('points', 0))))
        self.lines = tuple(lines)
        self.lines_of: tuple[tuple[Line, ...], ...] = tuple(
            tuple(line for line in lines if f in line.fields) for f in range(len(self.values))
        )
        self.point_lines = tuple(line for line in lines if line.points)  # the lines that score
        by_value: dict[int, list[int]] = {}  # number -> the fields showing it
        for f, v in enumerate(self.values):
            by_value.setdefault(v, []).append(f)
        self.by_value = {v: tuple(fs) for v, fs in by_value.items()}
        self.count_points: list[int] | None = p.get('count_points')
        if self.count_points is not None and len(self.count_points) != len(self.values) + 1:
            raise SheetError(f'area {spec.id!r}: count_points needs one entry per mark count (0..{len(self.values)})')
        self.marks = int(p.get('marks', 1))
        if self.marks not in (1, 2):
            raise SheetError(f'area {spec.id!r}: a field takes one or two marks, not {self.marks}')
        self.open_states = (EMPTY,) if self.marks == 1 else (EMPTY, CIRCLE)  # states that take another mark

    @property
    def size(self) -> int:
        return len(self.values)

    def entries(self, state: State, value: int | None) -> list[int]:
        if self.marks == 2:
            if value is None:
                return [f for f, v in enumerate(state) if v == EMPTY or v == CIRCLE]
            return [f for f in self.by_value.get(value, ()) if state[f] == EMPTY or state[f] == CIRCLE]
        if value is None:
            return [f for f, v in enumerate(state) if v == EMPTY]
        return [f for f in self.by_value.get(value, ()) if state[f] == EMPTY]

    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        if self.marks == 2 and state[field] == CIRCLE:
            state[field] = CROSS  # the second mark: the lines were complete already
            return []
        state[field] = CIRCLE if self.marks == 2 else CROSS
        return [
            line.bonus
            for line in self.lines_of[field]
            if line.bonus is not None and all(state[f] != EMPTY for f in line.fields)
        ]

    def score(self, state: State) -> int:
        points = 0
        for line in self.point_lines:
            for f in line.fields:
                if state[f] == EMPTY:
                    break
            else:
                points += line.points
        if self.count_points is not None:
            points += self.count_points[self.filled(state) if self.marks == 1 else state.count(CROSS)]
        return points

    @property
    def feature_size(self) -> int:
        return self.size * self.marks

    def features(self, state: State) -> list[float]:
        """A filled flag per field; with two marks, a crossed flag per field after them."""
        filled = [0.0 if v == EMPTY else 1.0 for v in state]
        if self.marks == 1:
            return filled
        return filled + [1.0 if v == CROSS else 0.0 for v in state]

    def field_message(self, field: int) -> Message:
        r, c = self.positions[field]
        return msg('{value} (row {row}, column {column})', value=self.values[field], row=r + 1, column=c + 1)

    def render(self, state: State) -> list[str]:
        at = {pos: f for f, pos in enumerate(self.positions)}
        row_bonus = {line.fields: line.bonus for line in self.lines}
        out = []
        width = 3 if self.marks == 1 else 5  # room for a circled number: (12)
        for r in range(self.rows):
            cells = []
            for c in range(self.columns):
                f = at.get((r, c))
                if f is None:
                    text = '.'
                elif state[f] == CIRCLE:
                    text = f'({self.values[f]})'
                else:
                    text = 'x' if state[f] != EMPTY else str(self.values[f])
                cells.append(text.rjust(width))
            fields = tuple(at[(r, c)] for c in range(self.columns) if (r, c) in at)
            bonus = row_bonus.get(fields)
            out.append(''.join(cells) + (f'  -> {bonus}' if bonus is not None else ''))
        return out

    def layout(self) -> tuple[Slot, ...]:
        """The cells as printed; row bonuses to the right, column bonuses and points below, then the notes."""
        p = self.spec.params
        at = {pos: f for f, pos in enumerate(self.positions)}
        slots: list[Slot] = []
        for r in range(self.rows):
            for c in range(self.columns):
                f = at.get((r, c))
                slots.append(Slot(r, c, BLANK_SLOT) if f is None else Slot(r, c, FIELD_SLOT, f, str(self.values[f])))
        for r, bonus in enumerate(p.get('row_bonuses') or ()):
            if bonus is not None:
                slots.append(Slot(r, self.columns, BONUS_SLOT, bonus=bonus))
        row = self.rows
        column_bonuses = p.get('column_bonuses') or ()
        if any(b is not None for b in column_bonuses):
            slots.extend(Slot(row, c, BONUS_SLOT, bonus=b) for c, b in enumerate(column_bonuses) if b is not None)
            row += 1
        column_points = p.get('column_points') or ()
        if any(column_points):
            slots.extend(Slot(row, c, POINTS_SLOT, text=str(n)) for c, n in enumerate(column_points) if n)
            row += 1
        for i, extra in enumerate(p.get('lines', ())):  # further lines (a diagonal): in the corner
            if extra.get('bonus') is not None:
                slots.append(Slot(self.rows, self.columns + i, BONUS_SLOT, bonus=extra['bonus']))
            elif extra.get('points'):
                slots.append(Slot(self.rows, self.columns + i, POINTS_SLOT, text=str(extra['points'])))
        if self.sum_of:
            dice = join([msg(die, 'area') for die in self.sum_of], ' + ')
            slots.append(Slot.note(row, 0, msg('a die counts as {dice}', dice=dice)))
            row += 1
        if self.marks == 2:
            slots.append(Slot.note(row, 0, msg('circle a number, then cross it; lines count circles')))
            row += 1
        if self.count_points is not None:
            table = '  '.join(f'{n}:{points}' for n, points in enumerate(self.count_points) if n)
            label = 'marks:points  {table}' if self.marks == 1 else 'crosses:points  {table}'
            slots.append(Slot.note(row, 0, msg(label, table=table)))
        return tuple(slots)
