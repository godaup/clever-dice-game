"""The performance caches never serve stale or shareable-mutable data."""

import copy
from dataclasses import replace

import pytest

from clever.agents import RandomAgent
from clever.engine import Action, DecisionPoint, Game, drive
from clever.engine.game import compile_sheet
from clever.sheets import load_sheet, parse_sheet

SHEET = load_sheet()


@pytest.mark.parametrize('players', [1, 3])
def test_cached_views_match_a_fresh_computation(players: int) -> None:
    agents = [RandomAgent(seed) for seed in range(players)]
    checked = 0

    def policy(game: Game, decision: DecisionPoint) -> dict[int, Action]:
        nonlocal checked
        for seat in range(game.n):
            for view in game.observe(seat).sheets:
                player = game.players[view.seat]
                assert dict(view.areas) == {a: tuple(s) for a, s in player.areas.items()}
                assert (view.foxes, dict(view.actions_earned), dict(view.actions_used)) == (
                    player.foxes,
                    player.earned,
                    player.used,
                )
                fresh = {a: area.score(player.areas[a]) for a, area in game.areas.items()}
                assert dict(view.score.areas) == fresh
                assert view.score.total == sum(fresh.values()) + player.foxes * min(fresh.values())
                checked += 1
        return {seat: agents[seat].decide(game.observe(seat)) for seat in decision.seats}

    for seed in range(5):
        drive(Game(SHEET, players, seed=seed), policy)
    assert checked > 100


def test_views_are_read_only() -> None:
    game = Game(SHEET, 2, seed=1)
    view = game.observe(0).own
    with pytest.raises(TypeError):
        view.areas['yellow'] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        view.actions_earned['reroll'] = 7  # type: ignore[index]
    with pytest.raises(TypeError):
        view.score.areas['yellow'] = 99  # type: ignore[index]


def test_compiled_once_per_sheet_object() -> None:
    assert compile_sheet(SHEET) is compile_sheet(SHEET)
    assert Game(SHEET, 1).areas is Game(SHEET, 2).areas


def test_an_edited_sheet_with_the_same_id_gets_its_own_areas() -> None:
    import json
    from importlib import resources

    data = json.loads(resources.files('clever.sheets').joinpath('data', 'ganz_schoen_clever.json').read_text('utf-8'))
    edited = copy.deepcopy(data)
    edited['areas'][2]['fields'][0]['min'] = 6  # green's first field now needs a 6
    sheet = parse_sheet(edited)
    assert sheet == SHEET  # Sheet equality ignores area parameters ...
    green = Game(sheet, 1).areas['green']
    assert green.entries(green.new_state(), 5) == []  # ... but the compiled areas are its own
    assert Game(SHEET, 1).areas['green'].entries(green.new_state(), 5) == [0]


def test_a_replaced_sheet_compiles_separately() -> None:
    other = replace(SHEET, name='variant')
    assert compile_sheet(other) is not compile_sheet(SHEET)
