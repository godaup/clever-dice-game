"""The uniform interface every area kind implements.

An :class:`Area` is built once per game from an :class:`~clever.sheets.AreaSpec` and holds no
player state: a player's state of an area is a plain ``list[int]`` with one slot per field (``EMPTY``
when free, ``CROSS`` when marked without a number, otherwise the number entered). The engine only
talks to areas through these hooks and never looks at the concrete kind.

:meth:`Area.layout` describes how the area is printed (its fields, bonuses and points as
:class:`Slot` objects on a grid of field-sized cells), so a sheet can be drawn from its data alone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from clever.sheets import AreaSpec, Bonus

EMPTY = 0
CROSS = -1

State = list[int]

# What a slot of an area's layout shows.
FIELD_SLOT = 'field'  # a field: ``field`` is its index, ``text`` what is printed in it while it is empty
BLANK_SLOT = 'blank'  # a cell without a field (printed as crossed out, or holding a symbol)
BONUS_SLOT = 'bonus'  # a printed bonus, earned by the field or line it sits next to
POINTS_SLOT = 'points'  # printed points (``text``), e.g. of a column or a track field
NOTE_SLOT = 'note'  # a line of small print from its cell on (``text``), e.g. a points table or a rule


@dataclass(frozen=True)
class Slot:
    """One printed element of an area, at a cell of a grid (rows and columns of field-sized cells)."""

    row: int
    column: int
    kind: str
    field: int | None = None
    text: str = ''
    bonus: Bonus | None = None


class Area(ABC):
    """Behaviour of one colour area.

    Args:
        spec: the area's definition from the sheet.
        wild: the colour of the wild die, which every area accepts.
    """

    def __init__(self, spec: AreaSpec, wild: str) -> None:
        self.spec = spec
        self.id = spec.id
        self.dice = frozenset(spec.dice) | {wild}
        self.sum_of: tuple[str, ...] = tuple(spec.params.get('sum', ()))

    @property
    @abstractmethod
    def size(self) -> int:
        """The number of fields (slots in the state list)."""

    def new_state(self) -> State:
        return [EMPTY] * self.size

    def accepts(self, die: str) -> bool:
        """Whether a die of this colour may be used in this area."""
        return die in self.dice

    def die_value(self, die: str, values: Mapping[str, int]) -> int:
        """The number a die stands for here (the sum of the paired dice for blue)."""
        if self.sum_of:
            return sum(values[d] for d in self.sum_of)
        return values[die]

    @abstractmethod
    def entries(self, state: State, value: int | None) -> list[int]:
        """The fields a number may go to; ``None`` is an X (a mark without a number)."""

    @abstractmethod
    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        """Fill a field (which must be one of :meth:`entries`) and return the bonuses earned."""

    @abstractmethod
    def score(self, state: State) -> int:
        """The area's points."""

    @abstractmethod
    def field_label(self, field: int) -> str:
        """A short human-readable name of a field, e.g. ``"r2c3=5"`` or ``"#4"``."""

    @abstractmethod
    def render(self, state: State) -> list[str]:
        """A plain-text view of the area (one or more lines, without the area name)."""

    @abstractmethod
    def layout(self) -> tuple[Slot, ...]:
        """How the area is printed: every field exactly once, plus its bonuses, points and notes."""

    @property
    def feature_size(self) -> int:
        """The length of :meth:`features`."""
        return self.size

    def features(self, state: State) -> list[float]:
        """The state as numbers for a network, in a fixed layout per area (here: a filled flag per field).

        Kinds whose entries carry numbers add them (see :class:`~clever.areas.TrackArea`).
        """
        return [0.0 if v == EMPTY else 1.0 for v in state]

    def filled(self, state: State) -> int:
        """The number of filled fields."""
        return len(state) - state.count(EMPTY)
