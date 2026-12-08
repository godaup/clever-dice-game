"""The uniform interface every area kind implements.

An :class:`Area` is built once per game from an :class:`~clever.sheets.AreaSpec` and holds no
player state: a player's state of an area is a plain ``list[int]`` with one slot per field (``EMPTY``
when free, ``CROSS`` when marked without a number, otherwise the number entered). The engine only
talks to areas through these hooks and never looks at the concrete kind.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from clever.sheets import AreaSpec, Bonus

EMPTY = 0
CROSS = -1

State = list[int]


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

    def filled(self, state: State) -> int:
        """The number of filled fields."""
        return len(state) - state.count(EMPTY)
