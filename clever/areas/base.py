"""The uniform interface every area kind implements.

An :class:`Area` is built once per game from an :class:`~clever.sheets.AreaSpec` and holds no
player state: a player's state of an area is a plain ``list[int]`` with one slot per field (``EMPTY``
when free, ``CROSS`` when marked without a number, ``STRUCK`` when lost (skipped), ``CIRCLE`` when
circled but not yet crossed, otherwise the number entered). The engine only talks to areas through
these hooks and never looks at the concrete kind.

:meth:`Area.layout` describes how the area is printed (its fields, bonuses and points as
:class:`Slot` objects on a grid of field-sized cells), so a sheet can be drawn from its data alone.
Field names and printed notes are :data:`~clever.i18n.Message` objects, so the page shows them in the
player's language; :meth:`Area.field_label` is the English name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

from clever.i18n import Message, english
from clever.sheets import AreaSpec, Bonus

EMPTY = 0
CROSS = -1
STRUCK = -2  # a field that can no longer be filled (skipped on a track that allows skipping)
CIRCLE = -3  # the first of two marks (a circle, then a cross)

State = list[int]

# What a slot of an area's layout shows.
FIELD_SLOT = 'field'  # a field: ``field`` is its index, ``text`` what is printed in it while it is empty
BLANK_SLOT = 'blank'  # a cell without a field (printed as crossed out, or holding a symbol)
BONUS_SLOT = 'bonus'  # a printed bonus, earned by the field or line it sits next to
POINTS_SLOT = 'points'  # printed points (``text``), e.g. of a column or a track field
NOTE_SLOT = 'note'  # small print from its cell on (``text``, translatable as ``message``), e.g. a rule


@dataclass(frozen=True)
class Slot:
    """One printed element of an area, at a cell of a grid (rows and columns of field-sized cells).

    ``column`` may be fractional (a bonus between two fields sits at half a column); ``shade`` tints a
    field's background (0: none, 1-4: four tints, e.g. to tell neighbouring regions apart).
    """

    row: int
    column: float
    kind: str
    field: int | None = None
    text: str = ''
    bonus: Bonus | None = None
    message: Message | None = None  # ``text`` as a translatable message (notes)
    shade: int = 0

    @classmethod
    def note(cls, row: int, column: int, message: Message) -> Slot:
        """A note slot: small print from its cell on, in English as ``text``."""
        return cls(row, column, NOTE_SLOT, text=english(message), message=message)


class Area(ABC):
    """Behaviour of one colour area.

    Args:
        spec: the area's definition from the sheet.
        wild: the colour of the wild die, which every area accepts.
    """

    keeps_value = False  # whether the number entered is kept (and so a placement must name it)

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

    @property
    def value_range(self) -> range:
        """The numbers a die can stand for here (1-6; two summed dice: 2-12), e.g. for a ``?`` bonus."""
        n = len(self.sum_of) or 1
        return range(n, 6 * n + 1)

    def die_value(self, die: str, values: Mapping[str, int]) -> int:
        """The number a die stands for here (the sum of the paired dice for blue)."""
        if self.sum_of:
            return sum(values[d] for d in self.sum_of)
        return values[die]

    @abstractmethod
    def entries(self, state: State, value: int | None) -> list[int]:
        """The fields a number may go to; ``None`` is an X (a mark without a number).

        An entry may fill more than its field (a whole region, or the fields it skips): the field is
        the one the player points at.
        """

    @abstractmethod
    def apply(self, state: State, field: int, value: int | None) -> list[Bonus]:
        """Fill a field (which must be one of :meth:`entries`) and return the bonuses earned, in order."""

    @abstractmethod
    def score(self, state: State) -> int:
        """The area's points."""

    @abstractmethod
    def field_message(self, field: int) -> Message:
        """A short name of a field, e.g. ``5 (row 2, column 3)`` or ``#4``, as a translatable message."""

    def field_label(self, field: int) -> str:
        """The field's name in English."""
        return english(self.field_message(field))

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
