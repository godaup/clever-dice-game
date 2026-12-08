import copy
import json
from collections import Counter
from importlib import resources

import pytest

from clever.areas import build_areas
from clever.sheets import ACTION, CHOICE, FOX, MARK, NUMBER, Bonus, SheetError, load_sheet, parse_bonus, parse_sheet


def raw() -> dict:
    path = resources.files('clever.sheets').joinpath('data', 'ganz_schoen_clever.json')
    return json.loads(path.read_text(encoding='utf-8'))


def test_loads() -> None:
    sheet = load_sheet()
    assert sheet.name == 'Ganz schön clever'
    assert sheet.dice == ('white', 'yellow', 'blue', 'green', 'orange', 'purple')
    assert sheet.wild == 'white'
    assert [a.id for a in sheet.areas] == ['yellow', 'blue', 'green', 'orange', 'purple']


@pytest.mark.parametrize('players, rounds', [(1, 6), (2, 6), (3, 5), (4, 4)])
def test_rounds(players: int, rounds: int) -> None:
    assert load_sheet().rounds_for(players) == rounds


def test_rounds_out_of_range() -> None:
    with pytest.raises(ValueError):
        load_sheet().rounds_for(5)


def test_bonus_sources_match_the_tracks() -> None:
    """Transcription check: each action has as many sources on the sheet as its track has slots."""
    sheet = load_sheet()
    counts = Counter(b.action for b in sheet.bonuses() if b.kind == ACTION)
    assert counts == {'reroll': 7, 'extra_die': 7}
    assert sheet.actions == {'reroll': 7, 'extra_die': 7}


def test_five_foxes() -> None:
    assert sum(1 for b in load_sheet().bonuses() if b.kind == FOX) == 5


def test_field_counts() -> None:
    areas = build_areas(load_sheet())
    assert {area_id: area.size for area_id, area in areas.items()} == {
        'yellow': 12,
        'blue': 11,
        'green': 11,
        'orange': 11,
        'purple': 11,
    }


def test_round_four_gift_is_a_choice() -> None:
    (gift,) = load_sheet().gifts[4]
    assert gift.kind == CHOICE
    assert [o.code for o in gift.options] == ['X:yellow|blue|green', '6:orange|purple']


@pytest.mark.parametrize(
    'spec, bonus',
    [
        ('fox', Bonus(FOX)),
        ('reroll', Bonus(ACTION, action='reroll')),
        ('X:blue', Bonus(MARK, areas=('blue',))),
        ('X:yellow|blue', Bonus(MARK, areas=('yellow', 'blue'))),
        ('4:orange', Bonus(NUMBER, areas=('orange',), value=4)),
    ],
)
def test_parse_bonus(spec: str, bonus: Bonus) -> None:
    assert parse_bonus(spec) == bonus
    assert bonus.code == spec


@pytest.mark.parametrize('spec', ['', 'X:', '7:orange', 'Y:blue', ['fox'], 3])
def test_parse_bad_bonus(spec: object) -> None:
    with pytest.raises(SheetError):
        parse_bonus(spec)


def test_unknown_area_in_bonus() -> None:
    data = raw()
    data['areas'][0]['row_bonuses'][0] = 'X:silver'
    with pytest.raises(SheetError, match='unknown area'):
        parse_sheet(data)


def test_unknown_action() -> None:
    data = raw()
    data['areas'][2]['fields'][0]['bonus'] = 'polish'
    with pytest.raises(SheetError, match='known action'):
        parse_sheet(data)


def test_unknown_area_kind() -> None:
    data = copy.deepcopy(raw())
    data['areas'][0]['kind'] = 'spiral'
    with pytest.raises(SheetError, match='unknown kind'):
        build_areas(parse_sheet(data))


def test_unknown_sheet() -> None:
    with pytest.raises(SheetError, match='unknown sheet'):
        load_sheet('nope')
