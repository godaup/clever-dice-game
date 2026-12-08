from collections.abc import Sequence

import pytest

from clever.areas import CROSS, EMPTY, Area, GridArea, TrackArea, build_areas
from clever.sheets import load_sheet


@pytest.fixture
def areas() -> dict[str, Area]:
    return build_areas(load_sheet())


def fill(area: Area, values: Sequence[int | None]) -> list[int]:
    """Enter numbers (None = X) into a fresh state, field by field via ``entries``."""
    state = area.new_state()
    for value in values:
        (field,) = area.entries(state, value)[:1]
        area.apply(state, field, value)
    return state


# ---------------------------------------------------------------- yellow


def test_yellow_entries_match_the_number(areas: dict[str, Area]) -> None:
    yellow = areas['yellow']
    assert isinstance(yellow, GridArea)
    state = yellow.new_state()
    threes = yellow.entries(state, 3)
    assert sorted(yellow.positions[f] for f in threes) == [(0, 0), (3, 1)]
    yellow.apply(state, threes[0], 3)
    assert len(yellow.entries(state, 3)) == 1
    assert yellow.entries(state, None) == [f for f in range(12) if f != threes[0]]


def mark(area: GridArea, state: list[int], cells: list[tuple[int, int]]) -> list[str]:
    earned = []
    for cell in cells:
        field = area.positions.index(cell)
        earned += [b.code for b in area.apply(state, field, area.values[field])]
    return earned


def test_yellow_row_bonus(areas: dict[str, Area]) -> None:
    yellow = areas['yellow']
    assert isinstance(yellow, GridArea)
    state = yellow.new_state()
    assert mark(yellow, state, [(0, 0), (0, 1)]) == []
    assert mark(yellow, state, [(0, 2)]) == ['X:blue']  # (0, 3) is pre-crossed


def test_yellow_diagonal_bonus(areas: dict[str, Area]) -> None:
    yellow = areas['yellow']
    assert isinstance(yellow, GridArea)
    state = yellow.new_state()
    assert mark(yellow, state, [(0, 0), (1, 1), (2, 2), (3, 3)]) == ['extra_die']


def test_yellow_column_points(areas: dict[str, Area]) -> None:
    yellow = areas['yellow']
    assert isinstance(yellow, GridArea)
    state = yellow.new_state()
    mark(yellow, state, [(0, 0), (1, 0), (2, 0)])  # (3, 0) is pre-crossed
    assert yellow.score(state) == 10
    mark(yellow, state, [(1, 3), (2, 3), (3, 3)])  # column 4; (0, 3) is pre-crossed
    assert yellow.score(state) == 10 + 20


def test_yellow_full_sheet(areas: dict[str, Area]) -> None:
    yellow = areas['yellow']
    state = [CROSS] * yellow.size
    assert yellow.score(state) == 10 + 14 + 16 + 20


# ---------------------------------------------------------------- blue


def test_blue_takes_the_sum_of_blue_and_white(areas: dict[str, Area]) -> None:
    blue = areas['blue']
    values = {'white': 4, 'blue': 3, 'yellow': 6}
    assert blue.accepts('blue') and blue.accepts('white') and not blue.accepts('yellow')
    assert blue.die_value('blue', values) == 7
    assert blue.die_value('white', values) == 7


@pytest.mark.parametrize('marks, points', [(0, 0), (1, 1), (4, 7), (9, 37), (11, 56)])
def test_blue_scores_by_count(areas: dict[str, Area], marks: int, points: int) -> None:
    blue = areas['blue']
    state = [CROSS] * marks + [EMPTY] * (blue.size - marks)
    assert blue.score(state) == points


def test_blue_column_one_has_two_fields(areas: dict[str, Area]) -> None:
    blue = areas['blue']
    assert isinstance(blue, GridArea)
    state = blue.new_state()
    assert mark(blue, state, [(1, 0)]) == []
    assert mark(blue, state, [(2, 0)]) == ['reroll']


def test_blue_row_and_column_at_once(areas: dict[str, Area]) -> None:
    blue = areas['blue']
    assert isinstance(blue, GridArea)
    state = blue.new_state()
    mark(blue, state, [(0, 2), (0, 3), (1, 1), (2, 1)])
    assert sorted(mark(blue, state, [(0, 1)])) == ['5:orange', 'X:green']


# ---------------------------------------------------------------- green


def test_green_minimums(areas: dict[str, Area]) -> None:
    green = areas['green']
    state = fill(green, [1, 2, 3])
    assert green.entries(state, 3) == []  # field 4 needs at least 4
    assert green.entries(state, 4) == [3]
    assert green.entries(state, None) == [3]  # an X ignores the minimum


def test_green_scores_the_last_field(areas: dict[str, Area]) -> None:
    green = areas['green']
    assert green.score(green.new_state()) == 0
    assert green.score(fill(green, [1, 2, 3, 4, 5])) == 15  # the rulebook's example
    assert green.score([CROSS] * 11) == 66


def test_green_field_bonus(areas: dict[str, Area]) -> None:
    green = areas['green']
    state = fill(green, [1, 2, 3])
    assert [b.code for b in green.apply(state, 3, 4)] == ['extra_die']


# ---------------------------------------------------------------- orange


def test_orange_multipliers_and_rulebook_example(areas: dict[str, Area]) -> None:
    orange = areas['orange']
    assert isinstance(orange, TrackArea)
    state = fill(orange, [5, 2, 3, 6])  # the 4th field doubles: 6 is entered as 12
    assert state[:4] == [5, 2, 3, 12]
    assert orange.score(state) == 22


def test_orange_takes_any_number(areas: dict[str, Area]) -> None:
    orange = areas['orange']
    state = fill(orange, [6])
    assert orange.entries(state, 1) == [1]


def test_orange_triple_and_full(areas: dict[str, Area]) -> None:
    orange = areas['orange']
    state = fill(orange, [1] * 10 + [6])
    assert state[-1] == 18
    assert orange.entries(state, 6) == []


# ---------------------------------------------------------------- purple


def test_purple_must_increase(areas: dict[str, Area]) -> None:
    purple = areas['purple']
    state = fill(purple, [2, 5])
    assert purple.entries(state, 5) == []
    assert purple.entries(state, 3) == []
    assert purple.entries(state, 6) == [2]


def test_purple_resets_after_six(areas: dict[str, Area]) -> None:
    purple = areas['purple']
    state = fill(purple, [2, 5, 6, 3])  # the rulebook's example
    assert purple.score(state) == 16
    after_six = fill(purple, [6])
    assert purple.entries(after_six, 1) == [1]
    assert purple.entries(after_six, 6) == [1]


def test_purple_first_field_takes_anything(areas: dict[str, Area]) -> None:
    purple = areas['purple']
    assert all(purple.entries(purple.new_state(), v) == [0] for v in range(1, 7))
