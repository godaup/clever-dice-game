"""Region areas: a grid cut into regions; one die marks a whole region.

The area's JSON parameters are:

* ``cells``: rows of strings, one character per cell: a region's letter, or ``.`` for no field. The
  cells of a letter form one region (they must touch orthogonally).
* ``start``: the letters of the regions marking may begin with; any other region must touch
  (orthogonally) a region marked already.
* ``region_bonuses``: a bonus per region letter, earned when the region is marked.
* ``column_points``: points per column whose fields are all marked.
* ``count_points``: points by the number of regions marked (index = regions).

A die marks a region whose size is at most its number (the rest of the number is lost); an X marks
any region that may be marked, whatever its size. The fields of the action space are the cells; a
region is chosen by its first cell (top row first, then left to right).
"""

from __future__ import annotations

from clever.areas.base import BLANK_SLOT, CROSS, EMPTY, FIELD_SLOT, POINTS_SLOT, Area, Slot, State
from clever.i18n import Message, msg
from clever.sheets import AreaSpec, Bonus, SheetError

SHADES = 4


class RegionsArea(Area):
    """Regions marked whole by a die at least their size, growing from start regions; column points."""

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        super().__init__(spec, wild)
        p = spec.params
        rows: list[str] = p.get('cells') or []
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            raise SheetError(f'area {spec.id!r}: cells must be a non-empty rectangle of strings')
        self.rows, self.columns = len(rows), len(rows[0])
        self.positions: list[tuple[int, int]] = []
        self.letters: list[str] = []
        at: dict[tuple[int, int], int] = {}
        for r, row in enumerate(rows):
            for c, letter in enumerate(row):
                if letter != '.':
                    at[(r, c)] = len(self.positions)
                    self.positions.append((r, c))
                    self.letters.append(letter)
        self.at = at
        order: list[str] = []
        for letter in self.letters:
            if letter not in order:
                order.append(letter)
        self.region_letters = tuple(order)
        self.cells_of: dict[str, tuple[int, ...]] = {
            letter: tuple(f for f, x in enumerate(self.letters) if x == letter) for letter in order
        }
        self.anchor = {letter: cells[0] for letter, cells in self.cells_of.items()}  # the cell that names it
        for letter, cells in self.cells_of.items():
            if not self._connected(cells):
                raise SheetError(f'area {spec.id!r}: region {letter!r} is not one connected piece')
        self.neighbours: dict[str, frozenset[str]] = {
            letter: frozenset(
                self.letters[at[(r + dr, c + dc)]]
                for f in cells
                for r, c in (self.positions[f],)
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (r + dr, c + dc) in at and self.letters[at[(r + dr, c + dc)]] != letter
            )
            for letter, cells in self.cells_of.items()
        }
        self.start = frozenset(p.get('start') or ())
        if not self.start or not self.start <= set(order):
            raise SheetError(f'area {spec.id!r}: start must name at least one of the regions')
        bonuses = p.get('region_bonuses') or {}
        if not set(bonuses) <= set(order):
            raise SheetError(f'area {spec.id!r}: region_bonuses name unknown regions')
        self.region_bonuses: dict[str, Bonus] = {k: v for k, v in bonuses.items() if v is not None}
        self.column_points: list[int] = list(p.get('column_points') or [0] * self.columns)
        if len(self.column_points) != self.columns:
            raise SheetError(f'area {spec.id!r}: one column_points entry per column')
        self.column_cells = tuple(
            tuple(at[(r, c)] for r in range(self.rows) if (r, c) in at) for c in range(self.columns)
        )
        self.count_points: list[int] | None = p.get('count_points')
        if self.count_points is not None and len(self.count_points) != len(order) + 1:
            raise SheetError(f'area {spec.id!r}: count_points needs one entry per region count (0..{len(order)})')
        self.shades = self._shades()

    def _connected(self, cells: tuple[int, ...]) -> bool:
        todo, seen = [cells[0]], {cells[0]}
        inside = set(cells)
        while todo:
            r, c = self.positions[todo.pop()]
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                f = self.at.get((r + dr, c + dc))
                if f is not None and f in inside and f not in seen:
                    seen.add(f)
                    todo.append(f)
        return len(seen) == len(cells)

    def _shades(self) -> dict[str, int]:
        """A shade per region so that touching regions differ (greedy colouring, 1-4)."""
        shades: dict[str, int] = {}
        for letter in self.region_letters:
            taken = {shades[n] for n in self.neighbours[letter] if n in shades}
            shades[letter] = next((s for s in range(1, SHADES + 1) if s not in taken), 1)
        return shades

    @property
    def size(self) -> int:
        return len(self.positions)

    def marked(self, state: State, letter: str) -> bool:
        return state[self.anchor[letter]] != EMPTY

    def open_regions(self, state: State) -> list[str]:
        """The unmarked regions that may be marked now (start regions, or touching a marked one)."""
        return [
            letter
            for letter in self.region_letters
            if not self.marked(state, letter)
            and (letter in self.start or any(self.marked(state, n) for n in self.neighbours[letter]))
        ]

    def entries(self, state: State, value: int | None) -> list[int]:
        return [
            self.anchor[letter]
            for letter in self.open_regions(state)
            if value is None or len(self.cells_of[letter]) <= value
        ]

    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        letter = self.letters[field]
        for f in self.cells_of[letter]:
            state[f] = CROSS
        bonus = self.region_bonuses.get(letter)
        return [bonus] if bonus is not None else []

    def score(self, state: State) -> int:
        points = sum(
            n
            for n, cells in zip(self.column_points, self.column_cells, strict=True)
            if n and all(state[f] for f in cells)
        )
        if self.count_points is not None:
            points += self.count_points[sum(1 for letter in self.region_letters if self.marked(state, letter))]
        return points

    def field_message(self, field: int) -> Message:
        r, c = self.positions[field]
        return msg(
            'region of {size} (row {row}, column {column})',
            size=len(self.cells_of[self.letters[field]]),
            row=r + 1,
            column=c + 1,
        )

    def render(self, state: State) -> list[str]:
        out = []
        for r in range(self.rows):
            cells = []
            for c in range(self.columns):
                f = self.at.get((r, c))
                if f is None:
                    cells.append(' ')
                else:
                    cells.append('x' if state[f] != EMPTY else self.letters[f])
            out.append(' '.join(cells))
        return out

    @property
    def feature_size(self) -> int:
        return self.size + len(self.region_letters)

    def features(self, state: State) -> list[float]:
        """A filled flag per cell, then per region whether it may be marked now."""
        open_now = set(self.open_regions(state))
        return [0.0 if v == EMPTY else 1.0 for v in state] + [
            1.0 if letter in open_now else 0.0 for letter in self.region_letters
        ]

    def layout(self) -> tuple[Slot, ...]:
        """The cells, tinted per region; a region's size in its first cell and its bonus in its last; column points."""
        slots: list[Slot] = []
        for r in range(self.rows):
            for c in range(self.columns):
                f = self.at.get((r, c))
                if f is None:
                    slots.append(Slot(r, c, BLANK_SLOT))
                    continue
                letter = self.letters[f]
                cells = self.cells_of[letter]
                text = ''
                if f == cells[0]:
                    text = ('▶' if letter in self.start else '') + str(len(cells))
                bonus = self.region_bonuses.get(letter) if f == cells[-1] else None
                slots.append(Slot(r, c, FIELD_SLOT, f, text, bonus=bonus, shade=self.shades[letter]))
        row = self.rows
        if any(self.column_points):
            slots.extend(Slot(row, c, POINTS_SLOT, text=str(n)) for c, n in enumerate(self.column_points) if n)
            row += 1
        slots.append(Slot.note(row, 0, msg('a die marks a whole region of at most its number')))
        slots.append(Slot.note(row + 1, 0, msg('begin at a region marked ▶, then go on next to marked ones')))
        if self.count_points is not None:
            table = '  '.join(f'{n}:{points}' for n, points in enumerate(self.count_points) if n)
            slots.append(Slot.note(row + 2, 0, msg('regions:points  {table}', table=table)))
        return tuple(slots)
