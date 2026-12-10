"""Track areas (green, orange, purple): fill the fields left to right without skipping.

The area's JSON parameters are:

* ``fields``: one object per field with optional ``min`` (the die must be at least this),
  ``multiplier`` (the number entered is value × multiplier), ``bonus`` (earned on filling it) and
  ``points`` (for ``score: last``).
* ``order``: ``"increasing"`` makes every number strictly higher than the previous one, except
  after ``reset_after`` (purple: anything may follow a 6).
* ``score``: ``"sum"`` of the entered numbers, or ``"last"``: the points of the last filled field.

An X (a mark without a number) fills the next field regardless of its minimum.
"""

from __future__ import annotations

from clever.areas.base import BONUS_SLOT, CROSS, EMPTY, FIELD_SLOT, POINTS_SLOT, Area, Slot, State
from clever.i18n import Message, msg
from clever.sheets import AreaSpec, Bonus, SheetError


class TrackArea(Area):
    """Fields filled in order; per-field minimums, multipliers and bonuses; sum or last-field score."""

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        super().__init__(spec, wild)
        p = spec.params
        fields = p.get('fields')
        if not fields:
            raise SheetError(f'area {spec.id!r}: a track needs fields')
        self.minimums: tuple[int, ...] = tuple(int(f.get('min', 1)) for f in fields)
        self.multipliers: tuple[int, ...] = tuple(int(f.get('multiplier', 1)) for f in fields)
        self.bonuses: tuple[Bonus | None, ...] = tuple(f.get('bonus') for f in fields)
        self.points: tuple[int, ...] = tuple(int(f.get('points', 0)) for f in fields)
        self.increasing = p.get('order') == 'increasing'
        self.reset_after: int | None = p.get('reset_after')
        self.scoring = p.get('score', 'sum')
        if self.scoring not in ('sum', 'last'):
            raise SheetError(f'area {spec.id!r}: unknown score {self.scoring!r}')
        if self.increasing and any(m != 1 for m in self.multipliers):
            raise SheetError(f'area {spec.id!r}: an increasing track cannot have multipliers')

    @property
    def size(self) -> int:
        return len(self.minimums)

    def next_field(self, state: State) -> int:
        """The index of the next free field (``size`` when full)."""
        try:
            return state.index(EMPTY)
        except ValueError:
            return len(state)

    def entries(self, state: State, value: int | None) -> list[int]:
        f = self.next_field(state)
        if f == len(state):
            return []
        if value is None:
            return [f]
        if value < self.minimums[f]:
            return []
        if self.increasing and f > 0:
            previous = state[f - 1]
            if previous != self.reset_after and value <= previous:
                return []
        return [f]

    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        state[field] = CROSS if value is None else value * self.multipliers[field]
        bonus = self.bonuses[field]
        return [bonus] if bonus is not None else []

    def score(self, state: State) -> int:
        if self.scoring == 'sum':
            return sum(state) + state.count(CROSS)  # an X adds nothing (CROSS is -1)
        filled = self.filled(state)
        return self.points[filled - 1] if filled else 0

    def field_message(self, field: int) -> Message:
        if self.multipliers[field] != 1:
            return msg('#{n} x{multiplier}', n=field + 1, multiplier=self.multipliers[field])
        if self.minimums[field] > 1:
            return msg('#{n} >={minimum}', n=field + 1, minimum=self.minimums[field])
        return msg('#{n}', n=field + 1)

    def render(self, state: State) -> list[str]:
        cells = []
        for f, v in enumerate(state):
            if v == CROSS:
                cells.append('X')
            elif v != EMPTY:
                cells.append(str(v))
            elif self.multipliers[f] != 1:
                cells.append(f'x{self.multipliers[f]}')
            elif self.minimums[f] > 1:
                cells.append(f'>={self.minimums[f]}')
            else:
                cells.append('_')
        return [' '.join(f'{c:>4}' for c in cells)]

    @property
    def feature_size(self) -> int:
        return 2 * self.size + 2

    def features(self, state: State) -> list[float]:
        """Per field filled and its number (scaled to the highest possible), then the next field's lowest die.

        The last two: the lowest die value the next field takes, over 6 (above 1 when none does), and
        whether the track is full.
        """
        top = 6.0 * max(self.multipliers)
        filled = [0.0 if v == EMPTY else 1.0 for v in state]
        numbers = [v / top if v > 0 else 0.0 for v in state]
        f = self.next_field(state)
        if f == len(state):
            return filled + numbers + [0.0, 1.0]
        low = self.minimums[f]
        if self.increasing and f > 0 and state[f - 1] != self.reset_after:
            low = max(low, state[f - 1] + 1)  # an X before (CROSS, -1) leaves the minimum
        return filled + numbers + [low / 6.0, 0.0]

    def layout(self) -> tuple[Slot, ...]:
        """The fields in a row (minimums and multipliers printed in them), bonuses and points below."""
        slots: list[Slot] = []
        bonus_row = 1 if any(b is not None for b in self.bonuses) else 0
        points_row = bonus_row + 1 if self.scoring == 'last' else bonus_row
        for f in range(self.size):
            text = ''
            if self.multipliers[f] != 1:
                text = f'×{self.multipliers[f]}'
            elif self.minimums[f] > 1:
                text = f'≥{self.minimums[f]}'
            slots.append(Slot(0, f, FIELD_SLOT, f, text))
            bonus = self.bonuses[f]
            if bonus is not None:
                slots.append(Slot(bonus_row, f, BONUS_SLOT, bonus=bonus))
            if self.scoring == 'last':
                slots.append(Slot(points_row, f, POINTS_SLOT, text=str(self.points[f])))
        if self.increasing:
            rule = msg('each number higher than the one before')
            if self.reset_after is not None:
                rule = msg('each number higher than the one before, anything after a {n}', n=self.reset_after)
            slots.append(Slot.note(points_row + 1, 0, rule))
        return tuple(slots)
