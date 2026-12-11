"""Track areas: fill the fields from left to right.

The area's JSON parameters are:

* ``fields``: one object per field with optional ``min`` (the die must be at least this),
  ``multiplier`` (the number entered is value × multiplier), ``bonus`` (earned on filling it),
  ``bonus_min`` (the bonus only for a number of at least this) and ``points`` (for ``score: last``).
* ``order``: every number compared with the previous one: ``"increasing"`` (strictly higher),
  ``"decreasing"`` (strictly lower), ``"not_decreasing"`` (at least as high) or ``"not_increasing"``
  (at most as high); after ``reset_after`` (e.g. a 6) anything may follow. An X sets no bound.
* ``skip``: a number may go to any free field further right; the fields it skips are lost
  (``STRUCK``), and the order compares with the last number entered.
* ``pair_bonuses``: a bonus (or ``null``) between each field and the next, earned when both are filled
  with numbers or X's (not lost).
* ``value_bonuses``: bonuses by the number entered, e.g. ``{"3": "3:pink", "5": "fox"}`` (another 3 in
  the next field, or a fox); ``value_points``: extra points per entry of a number, e.g. ``{"2": 2}``.
  Both need tracks without multipliers.
* ``score``: ``"sum"`` of the numbers, ``"last"`` (the points of the last field filled), ``"count"``
  (``count_points[number of fields filled]``) or ``"pairs"`` (the fields in pairs, each complete pair
  scoring its first number minus its second, an X as 0, and never below 0).

An X (a mark without a number) fills the next field regardless of its minimum.
"""

from __future__ import annotations

from collections.abc import Mapping

from clever.areas.base import BONUS_SLOT, CROSS, EMPTY, FIELD_SLOT, POINTS_SLOT, STRUCK, Area, Slot, State
from clever.i18n import Message, msg
from clever.sheets import AreaSpec, Bonus, SheetError

ORDERS = ('increasing', 'decreasing', 'not_decreasing', 'not_increasing')
SCORES = ('sum', 'last', 'count', 'pairs')
ORDER_RULES = {
    'increasing': 'each number higher than the one before',
    'decreasing': 'each number lower than the one before',
    'not_decreasing': 'each number at least as high as the one before',
    'not_increasing': 'each number at most as high as the one before',
}


def _follows(order: str, previous: int, value: int) -> bool:
    if order == 'increasing':
        return value > previous
    if order == 'decreasing':
        return value < previous
    if order == 'not_decreasing':
        return value >= previous
    return value <= previous


def _numbers(table: Mapping[str, object] | None, name: str, spec: AreaSpec) -> dict[int, object]:
    out: dict[int, object] = {}
    for key, item in (table or {}).items():
        if not str(key).isdigit() or not 1 <= int(key) <= 6:
            raise SheetError(f'area {spec.id!r}: {name} are keyed by a number from 1 to 6, not {key!r}')
        out[int(key)] = item
    return out


class TrackArea(Area):
    """Fields filled left to right: minimums, multipliers, orders, skipping, bonuses and effects, several scorings."""

    keeps_value = True

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        super().__init__(spec, wild)
        p = spec.params
        fields = p.get('fields')
        if not fields:
            raise SheetError(f'area {spec.id!r}: a track needs fields')
        self.minimums: tuple[int, ...] = tuple(int(f.get('min', 1)) for f in fields)
        self.multipliers: tuple[int, ...] = tuple(int(f.get('multiplier', 1)) for f in fields)
        self.bonuses: tuple[Bonus | None, ...] = tuple(f.get('bonus') for f in fields)
        self.bonus_minimums: tuple[int | None, ...] = tuple(f.get('bonus_min') for f in fields)
        self.points: tuple[int, ...] = tuple(int(f.get('points', 0)) for f in fields)
        self.order: str | None = p.get('order')
        if self.order is not None and self.order not in ORDERS:
            raise SheetError(f'area {spec.id!r}: unknown order {self.order!r}; known: {", ".join(ORDERS)}')
        self.increasing = self.order == 'increasing'
        self.reset_after: int | None = p.get('reset_after')
        self.skip = bool(p.get('skip', False))
        self.scoring = p.get('score', 'sum')
        if self.scoring not in SCORES:
            raise SheetError(f'area {spec.id!r}: unknown score {self.scoring!r}')
        if self.order is not None and any(m != 1 for m in self.multipliers):
            raise SheetError(f'area {spec.id!r}: an ordered track cannot have multipliers')
        pair_bonuses = p.get('pair_bonuses')
        if pair_bonuses is not None and len(pair_bonuses) != len(fields) - 1:
            raise SheetError(f'area {spec.id!r}: one pair bonus (or null) between each field and the next')
        self.pair_bonuses: tuple[Bonus | None, ...] = tuple(pair_bonuses or ())
        self.value_bonuses: dict[int, Bonus] = _numbers(p.get('value_bonuses'), 'value_bonuses', spec)  # type: ignore
        self.value_points: dict[int, int] = {
            v: int(n) for v, n in _numbers(p.get('value_points'), 'value_points', spec).items()  # type: ignore
        }
        if (self.value_bonuses or self.value_points) and any(m != 1 for m in self.multipliers):
            raise SheetError(f'area {spec.id!r}: number effects need a track without multipliers')
        self.count_points: list[int] | None = p.get('count_points')
        if self.scoring == 'count' and (self.count_points is None or len(self.count_points) != len(fields) + 1):
            raise SheetError(f'area {spec.id!r}: score "count" needs count_points for 0..{len(fields)} fields')
        if self.scoring == 'pairs' and len(fields) % 2:
            raise SheetError(f'area {spec.id!r}: score "pairs" needs an even number of fields')

    @property
    def size(self) -> int:
        return len(self.minimums)

    def next_field(self, state: State) -> int:
        """The index of the next free field (``size`` when full); with skipping, the first one still open."""
        try:
            return state.index(EMPTY)
        except ValueError:
            return len(state)

    def _previous(self, state: State, field: int) -> int:
        """The number a new entry at ``field`` is compared with (0: none, e.g. after an X).

        Lost fields, and the free ones an entry would skip, are passed over.
        """
        for f in range(field - 1, -1, -1):
            if state[f] != STRUCK and state[f] != EMPTY:
                return state[f] if state[f] > 0 else 0
        return 0

    def _allowed(self, state: State, field: int, value: int) -> bool:
        if value < self.minimums[field]:
            return False
        if self.order is not None:
            previous = self._previous(state, field)
            if previous and previous != self.reset_after and not _follows(self.order, previous, value):
                return False
        return True

    def entries(self, state: State, value: int | None) -> list[int]:
        f = self.next_field(state)
        if f == len(state):
            return []
        if value is None:
            return [f]
        if not self.skip:
            if value < self.minimums[f]:
                return []
            if self.increasing and f > 0:
                previous = state[f - 1]
                if previous != self.reset_after and value <= previous:
                    return []
            elif self.order is not None and not self._allowed(state, f, value):
                return []
            return [f]
        return [g for g in range(f, len(state)) if self._allowed(state, g, value)]

    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        if self.skip:
            for f in range(field):
                if state[f] == EMPTY:
                    state[f] = STRUCK
        state[field] = CROSS if value is None else value * self.multipliers[field]
        earned: list[Bonus] = []
        bonus = self.bonuses[field]
        threshold = self.bonus_minimums[field]
        if bonus is not None and (threshold is None or (value is not None and state[field] >= threshold)):
            earned.append(bonus)
        if self.pair_bonuses:
            for left in (field - 1, field):
                if 0 <= left < len(self.pair_bonuses):
                    pair = self.pair_bonuses[left]
                    if pair is not None and all(state[f] not in (EMPTY, STRUCK) for f in (left, left + 1)):
                        earned.append(pair)
        if value is not None and value in self.value_bonuses:
            earned.append(self.value_bonuses[value])
        return earned

    def entered(self, state: State) -> int:
        """The fields filled with a number or an X (not lost)."""
        return sum(1 for v in state if v != EMPTY and v != STRUCK)

    def score(self, state: State) -> int:
        if self.scoring == 'sum':
            points = sum(v for v in state if v > 0)
        elif self.scoring == 'last':
            last = max((f for f, v in enumerate(state) if v != EMPTY and v != STRUCK), default=-1)
            points = self.points[last] if last >= 0 else 0
        elif self.scoring == 'count':
            assert self.count_points is not None
            points = self.count_points[self.entered(state)]
        else:
            points = 0
            for f in range(0, len(state), 2):
                first, second = state[f], state[f + 1]
                if first not in (EMPTY, STRUCK) and second not in (EMPTY, STRUCK):
                    points += max(0, max(first, 0) - max(second, 0))  # a pair never scores below 0
        if self.value_points:
            points += sum(self.value_points.get(v, 0) for v in state)
        return points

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
            elif v == STRUCK:
                cells.append('/')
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
        return 2 * self.size + 2 + (1 if self.order in ('decreasing', 'not_increasing') else 0)

    def features(self, state: State) -> list[float]:
        """Per field filled and its number (scaled to the highest possible), then the next field's lowest die.

        The last two: the lowest die value the next field takes, over 6 (above 1 when none does), and
        whether the track is full. A track whose numbers fall adds the highest die the next field takes.
        """
        top = 6.0 * max(self.multipliers)
        filled = [0.0 if v == EMPTY else 1.0 for v in state]
        numbers = [v / top if v > 0 else 0.0 for v in state]
        falling = self.order in ('decreasing', 'not_increasing')
        f = self.next_field(state)
        if f == len(state):
            return filled + numbers + [0.0, 1.0] + ([0.0] if falling else [])
        low = self.minimums[f]
        if self.increasing and f > 0 and state[f - 1] != self.reset_after:
            low = max(low, state[f - 1] + 1)  # an X before (CROSS, -1) leaves the minimum
        elif self.order == 'not_decreasing':
            previous = self._previous(state, f)
            if previous and previous != self.reset_after:
                low = max(low, previous)
        out = filled + numbers + [low / 6.0, 0.0]
        if falling:
            previous = self._previous(state, f)
            high = 6
            if previous and previous != self.reset_after:
                high = min(6, previous - (1 if self.order == 'decreasing' else 0))
            out.append(high / 6.0)
        return out

    def layout(self) -> tuple[Slot, ...]:
        """The fields in a row (minimums and multipliers printed in them), then the rows below them.

        Below the fields: the bonuses between fields, bonus thresholds, field bonuses, points, number
        effects and the rules.
        """
        slots: list[Slot] = []
        row = 1
        for f in range(self.size):
            text = ''
            if self.multipliers[f] != 1:
                text = f'×{self.multipliers[f]}'
            elif self.minimums[f] > 1:
                text = f'≥{self.minimums[f]}'
            slots.append(Slot(0, f, FIELD_SLOT, f, text))
        if any(b is not None for b in self.pair_bonuses):
            slots.extend(Slot(row, f + 0.5, BONUS_SLOT, bonus=b) for f, b in enumerate(self.pair_bonuses) if b)
            row += 1
        if any(t is not None and b is not None for t, b in zip(self.bonus_minimums, self.bonuses, strict=True)):
            slots.extend(
                Slot(row, f, POINTS_SLOT, text=f'≥{t}')
                for f, (t, b) in enumerate(zip(self.bonus_minimums, self.bonuses, strict=True))
                if t is not None and b is not None
            )
            row += 1
        if any(b is not None for b in self.bonuses):
            slots.extend(Slot(row, f, BONUS_SLOT, bonus=b) for f, b in enumerate(self.bonuses) if b is not None)
            row += 1
        if self.scoring == 'last':
            slots.extend(Slot(row, f, POINTS_SLOT, text=str(self.points[f])) for f in range(self.size))
            row += 1
        effects = sorted(set(self.value_bonuses) | set(self.value_points))
        if effects:
            column = 0.0
            for value in effects:
                slots.append(Slot(row, column, POINTS_SLOT, text=f'{value}:'))
                column += 0.7
                if value in self.value_bonuses:
                    slots.append(Slot(row, column, BONUS_SLOT, bonus=self.value_bonuses[value]))
                    column += 1
                if value in self.value_points:
                    slots.append(Slot(row, column, POINTS_SLOT, text=f'+{self.value_points[value]}'))
                    column += 1
                column += 0.3
            row += 1
        rules: list[Message] = []
        if self.order is not None:
            rule = msg(ORDER_RULES[self.order])
            if self.reset_after is not None:
                rule = msg('{rule}, anything after a {n}', rule=rule, n=self.reset_after)
            rules.append(rule)
        if self.skip:
            rules.append(msg('fields may be skipped; skipped fields are lost'))
        if self.scoring == 'count':
            assert self.count_points is not None
            table = '  '.join(f'{n}:{points}' for n, points in enumerate(self.count_points) if n)
            rules.append(msg('fields:points  {table}', table=table))
        if self.scoring == 'pairs':
            rules.append(msg('each pair scores its first number minus its second (at least 0)'))
        for rule in rules:
            slots.append(Slot.note(row, 0, rule))
            row += 1
        return tuple(slots)
