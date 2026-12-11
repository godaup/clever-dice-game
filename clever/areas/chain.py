"""Chain areas: a row that grows from a printed number in the middle, outwards on both sides.

The area's JSON parameters are:

* ``start``: the number printed in the middle.
* ``left`` / ``right``: the fields on each side, listed **from the middle outwards**, each an object
  with an optional ``bonus`` and ``points``.
* ``step``: ``"lower_higher"`` (default): a number on the left must be lower than its neighbour
  towards the middle, a number on the right higher; ``"one"``: exactly one lower / one higher.
* ``restart``: the start number may always be entered (on either side), whatever its neighbour.
* ``score``: ``"ends"`` (default): the points of the outermost filled field on each side;
  ``"sum"``: the numbers entered.

Each side is filled from the middle outwards, without gaps. A number goes to the next field of a side
whose rule it meets (both sides may be possible); an X fills the next field of either side and sets
no bound for the field after it.
"""

from __future__ import annotations

from clever.areas.base import BLANK_SLOT, BONUS_SLOT, CROSS, EMPTY, FIELD_SLOT, POINTS_SLOT, Area, Slot, State
from clever.i18n import Message, msg
from clever.sheets import AreaSpec, Bonus, SheetError

STEPS = ('lower_higher', 'one')


class ChainArea(Area):
    """Two tracks that start at a printed middle number, one falling to the left, one rising to the right."""

    keeps_value = True

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        super().__init__(spec, wild)
        p = spec.params
        try:
            self.start = int(p['start'])
            left, right = list(p['left']), list(p['right'])
        except KeyError as missing:
            raise SheetError(f'area {spec.id!r}: a chain needs {missing}') from None
        if not left or not right:
            raise SheetError(f'area {spec.id!r}: a chain needs fields on both sides')
        self.step = p.get('step', 'lower_higher')
        if self.step not in STEPS:
            raise SheetError(f'area {spec.id!r}: unknown step {self.step!r}; known: {", ".join(STEPS)}')
        self.restart = bool(p.get('restart', False))
        self.scoring = p.get('score', 'ends')
        if self.scoring not in ('ends', 'sum'):
            raise SheetError(f'area {spec.id!r}: unknown score {self.scoring!r}')
        # State order: the left side from the middle outwards, then the right side from the middle outwards.
        self.n_left = len(left)
        fields = left + right
        self.bonuses: tuple[Bonus | None, ...] = tuple(f.get('bonus') for f in fields)
        self.points: tuple[int, ...] = tuple(int(f.get('points', 0)) for f in fields)
        self.sides = (range(0, self.n_left), range(self.n_left, len(fields)))

    @property
    def size(self) -> int:
        return len(self.bonuses)

    def _next(self, state: State, side: range) -> tuple[int, int] | None:
        """The next field of a side and the bound its number is compared with (0: none, after an X)."""
        previous = self.start
        for f in side:
            if state[f] == EMPTY:
                return f, previous
            previous = state[f] if state[f] > 0 else 0
        return None

    def _fits(self, left: bool, previous: int, value: int) -> bool:
        if self.restart and value == self.start:
            return True
        if not previous:
            return True
        if self.step == 'one':
            return value == (previous - 1 if left else previous + 1)
        return value < previous if left else value > previous

    def entries(self, state: State, value: int | None) -> list[int]:
        found = []
        for i, side in enumerate(self.sides):
            nxt = self._next(state, side)
            if nxt is not None and (value is None or self._fits(i == 0, nxt[1], value)):
                found.append(nxt[0])
        return found

    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        state[field] = CROSS if value is None else value
        bonus = self.bonuses[field]
        return [bonus] if bonus is not None else []

    def score(self, state: State) -> int:
        if self.scoring == 'sum':
            return sum(v for v in state if v > 0)
        points = 0
        for side in self.sides:
            outer = [f for f in side if state[f] != EMPTY]
            if outer:
                points += self.points[outer[-1]]
        return points

    def field_message(self, field: int) -> Message:
        if field < self.n_left:
            return msg('left #{n}', n=field + 1)
        return msg('right #{n}', n=field - self.n_left + 1)

    def render(self, state: State) -> list[str]:
        def cell(f: int) -> str:
            v = state[f]
            return 'X' if v == CROSS else ('_' if v == EMPTY else str(v))

        left = [cell(f) for f in reversed(self.sides[0])]
        right = [cell(f) for f in self.sides[1]]
        return [' '.join(f'{c:>3}' for c in [*left, f'[{self.start}]', *right])]

    @property
    def feature_size(self) -> int:
        return 2 * self.size + 4

    def features(self, state: State) -> list[float]:
        """Per field filled and its number (over 12), then per side its next field's bound and whether it is full."""
        filled = [0.0 if v == EMPTY else 1.0 for v in state]
        numbers = [v / 12.0 if v > 0 else 0.0 for v in state]
        tail = []
        for side in self.sides:
            nxt = self._next(state, side)
            tail.extend([0.0, 1.0] if nxt is None else [nxt[1] / 12.0, 0.0])
        return filled + numbers + tail

    def _column(self, field: int) -> int:
        """Where a field is printed: the left side mirrored, the start number between the sides."""
        return self.n_left - 1 - field if field < self.n_left else field + 1

    def layout(self) -> tuple[Slot, ...]:
        """The fields in a row around the printed start number, bonuses and points below."""
        slots: list[Slot] = [Slot(0, self.n_left, BLANK_SLOT, text=str(self.start))]
        row = 1
        for f in range(self.size):
            slots.append(Slot(0, self._column(f), FIELD_SLOT, f))
        if any(b is not None for b in self.bonuses):
            slots.extend(Slot(row, self._column(f), BONUS_SLOT, bonus=b) for f, b in enumerate(self.bonuses) if b)
            row += 1
        if self.scoring == 'ends':
            slots.extend(Slot(row, self._column(f), POINTS_SLOT, text=str(p)) for f, p in enumerate(self.points))
            row += 1
        if self.step == 'one':
            rule = msg('left: exactly one lower than its neighbour; right: exactly one higher')
        else:
            rule = msg('left: lower than its neighbour; right: higher')
        if self.restart:
            rule = msg('{rule}; a {n} may always be entered', rule=rule, n=self.start)
        slots.append(Slot.note(row, 0, rule))
        return tuple(slots)
