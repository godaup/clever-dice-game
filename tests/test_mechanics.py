"""The later mechanics (docs/rules/mechanics.md): new area kinds and parameters, ``?`` bonuses,
track bonuses and returns, each on a small sheet of its own, then the bundled sheets that use them."""

from collections.abc import Sequence
from typing import Any

import pytest
from click.testing import CliRunner

from clever.agents import AGENTS, build_agent
from clever.areas import CIRCLE, CROSS, EMPTY, STRUCK, Area, ChainArea, GridArea, RegionsArea, TrackArea, build_areas
from clever.cli import main
from clever.engine import (
    PLATTER,
    POOL,
    SKIP,
    Action,
    ActionKind,
    DecisionKind,
    Game,
    GameRecord,
    Roll,
    ScriptedDice,
    placements,
)
from clever.engine.events import Event
from clever.engine.record import play_and_record
from clever.env import ActionSpace, FlatEncoder
from clever.i18n import Translator, english
from clever.play.achievements import counts
from clever.play.analysis import policy_for
from clever.play.session import ConfigError, GameConfig, HumanSession, menu_options
from clever.play.svg import sheet_svg
from clever.play.words import event_message, move_message
from clever.sheets import ANY, Sheet, SheetError, load_sheet, parse_bonus, parse_sheet


def make(areas: Sequence[dict[str, Any]], **extra: Any) -> Sheet:
    """A sheet of the given areas, the dice white (wild), red and blue."""
    data: dict[str, Any] = {
        'id': 'test',
        'name': 'Test',
        'dice': ['white', 'red', 'blue'],
        'wild': 'white',
        'rounds': {'1': 6, '2': 6, '3': 5, '4': 4},
        'actions': {'reroll': 7},
        'areas': list(areas),
    }
    data.update(extra)
    return parse_sheet(data)


def area(spec: dict[str, Any]) -> Area:
    """One area (on the red die) built from its parameters."""
    sheet = make(
        [{'id': 'red', 'dice': ['red'], **spec}, {'id': 'blue', 'kind': 'track', 'dice': ['blue'], 'fields': [{}]}]
    )
    return build_areas(sheet)['red']


def track(**params: Any) -> TrackArea:
    params.setdefault('fields', [{} for _ in range(6)])
    built = area({'kind': 'track', **params})
    assert isinstance(built, TrackArea)
    return built


def codes(bonuses: Sequence[Any]) -> list[str]:
    return [b.code for b in bonuses]


def roll(**values: int) -> Roll:
    return list(values.items())


# ---------------------------------------------------------------- the sheet format


def test_any_bonus_round_trips() -> None:
    bonus = parse_bonus('?:red|blue')
    assert bonus.kind == ANY and bonus.areas == ('red', 'blue') and bonus.code == '?:red|blue'
    with pytest.raises(SheetError, match='unknown area'):
        make([{'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{'bonus': '?:green'}]}])


def test_action_tracks_with_a_bonus_for_the_last_slot() -> None:
    sheet = make(
        [{'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}]}],
        actions={'reroll': 3, 'return': {'slots': 2, 'bonus': 'fox'}},
    )
    assert sheet.actions == {'reroll': 3, 'return': 2}
    assert sheet.track_bonuses['return'].code == 'fox'
    with pytest.raises(SheetError, match='at least one slot'):
        make([{'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}]}], actions={'reroll': 0})


def test_bonuses_anywhere_in_an_areas_parameters_are_parsed() -> None:
    red = track(
        pair_bonuses=[None, 'fox', None, None, None],
        value_bonuses={'6': 'X:blue'},
        fields=[{}, {}, {'bonus': ['fox', '2:blue']}, {}, {}, {}],
    )
    assert red.pair_bonuses[1] is not None and red.pair_bonuses[1].code == 'fox'
    assert red.value_bonuses[6].code == 'X:blue'
    assert red.bonuses[2] is not None and red.bonuses[2].code == 'fox or 2:blue'


# ---------------------------------------------------------------- tracks


@pytest.mark.parametrize(
    'order, sequence, refused',
    [
        ('decreasing', [5, 3, 1], 3),
        ('not_decreasing', [2, 2, 5], 4),
        ('not_increasing', [5, 5, 2], 3),
    ],
)
def test_track_orders(order: str, sequence: list[int], refused: int) -> None:
    red = track(order=order)
    state = red.new_state()
    for f, value in enumerate(sequence):
        assert red.entries(state, value) == [f]
        red.apply(state, f, value)
    assert red.entries(state, refused) == []


def test_after_the_reset_number_and_after_an_x_anything_follows() -> None:
    red = track(order='decreasing', reset_after=1)
    state = red.new_state()
    red.apply(state, 0, 1)
    assert red.entries(state, 6) == [1]
    red.apply(state, 1, 6)
    red.apply(state, 2, None)  # an X sets no bound
    assert red.entries(state, 6) == [3]


def test_skipping_loses_the_fields_passed_over() -> None:
    red = track(order='increasing', skip=True, score='count', count_points=[0, 1, 3, 6, 10, 15, 21])
    state = red.new_state()
    assert red.entries(state, 4) == [0, 1, 2, 3, 4, 5]
    red.apply(state, 2, 4)
    assert state[:3] == [STRUCK, STRUCK, 4]
    assert red.entries(state, 3) == []  # compared with the 4, wherever it goes
    assert red.entries(state, 5) == [3, 4, 5]
    assert red.score(state) == 1  # one field entered; lost fields count for nothing


def test_skipping_respects_minimums() -> None:
    red = track(skip=True, fields=[{}, {'min': 5}, {}, {'min': 5}])
    assert red.entries(red.new_state(), 3) == [0, 2]


def test_a_field_bonus_with_a_threshold() -> None:
    red = track(fields=[{'bonus': 'fox', 'bonus_min': 4}, {'bonus': 'fox', 'bonus_min': 4}])
    state = red.new_state()
    assert codes(red.apply(state, 0, 3)) == []
    assert codes(red.apply(state, 1, 4)) == ['fox']


def test_bonuses_between_fields() -> None:
    red = track(pair_bonuses=['fox', None, 'X:blue', None, None])
    state = red.new_state()
    assert codes(red.apply(state, 0, 2)) == []
    assert codes(red.apply(state, 1, 3)) == ['fox']
    red.apply(state, 2, 1)
    assert codes(red.apply(state, 3, None)) == ['X:blue']  # an X counts as filled


def test_a_bonus_between_fields_is_lost_with_a_skipped_field() -> None:
    red = track(skip=True, pair_bonuses=['fox', 'fox', None, None, None])
    state = red.new_state()
    assert codes(red.apply(state, 2, 3)) == []  # fields 0 and 1 lost: neither pair bonus comes


def test_number_effects() -> None:
    red = track(value_bonuses={'6': 'X:blue'}, value_points={'1': 3})
    state = red.new_state()
    assert codes(red.apply(state, 0, 6)) == ['X:blue']
    red.apply(state, 1, 1)
    red.apply(state, 2, 1)
    assert red.score(state) == 6 + 1 + 1 + 3 + 3
    with pytest.raises(SheetError, match='without multipliers'):
        track(value_points={'1': 3}, fields=[{'multiplier': 2}])


def test_count_and_pairs_scoring() -> None:
    counted = track(score='count', count_points=[0, 2, 5, 9, 14, 20, 27], fields=[{}] * 6)
    assert counted.score([4, CROSS, 1, EMPTY, EMPTY, EMPTY]) == 9
    pairs = track(score='pairs', fields=[{}, {}, {'multiplier': 2}, {'multiplier': 2}, {}, {}])
    assert pairs.score([6, 2, 10, 4, 3, EMPTY]) == 4 + 6  # an open pair scores nothing
    assert pairs.score([2, 6, CROSS, 2, 5, CROSS]) == 0 + 0 + 5  # never below 0; an X counts as 0
    with pytest.raises(SheetError, match='even number'):
        track(score='pairs', fields=[{}] * 5)


def test_an_ordered_track_takes_no_multipliers() -> None:
    with pytest.raises(SheetError, match='multipliers'):
        track(order='increasing', fields=[{'multiplier': 2}])


# ---------------------------------------------------------------- two marks per field


def test_a_field_is_circled_then_crossed() -> None:
    red = area(
        {
            'kind': 'grid',
            'marks': 2,
            'cells': [[1, 2], [3, 4]],
            'row_bonuses': ['fox', None],
            'count_points': [0, 5, 11, 18, 26],
        }
    )
    assert isinstance(red, GridArea)
    state = red.new_state()
    assert codes(red.apply(state, 0, 1)) == []
    assert state[0] == CIRCLE and red.entries(state, 1) == [0]
    assert codes(red.apply(state, 1, 2)) == ['fox']  # the row is complete once circled
    assert red.score(state) == 0  # circles score nothing
    assert codes(red.apply(state, 1, 2)) == []  # the second mark earns the line no second time
    assert state[1] == CROSS and red.entries(state, 2) == []
    assert red.score(state) == 5
    assert red.entries(state, None) == [0, 2, 3]  # an X advances any field that takes a mark


# ---------------------------------------------------------------- chains


def chain(**params: Any) -> ChainArea:
    built = area(
        {
            'kind': 'chain',
            'start': 4,
            'left': [{'points': 1}, {'points': 3, 'bonus': 'fox'}, {'points': 6}],
            'right': [{'points': 1}, {'points': 3}, {'points': 6, 'bonus': 'X:blue'}],
            **params,
        }
    )
    assert isinstance(built, ChainArea)
    return built


def test_a_chain_falls_to_the_left_and_rises_to_the_right() -> None:
    red = chain()
    state = red.new_state()
    assert red.entries(state, 3) == [0] and red.entries(state, 5) == [3] and red.entries(state, 4) == []
    red.apply(state, 0, 3)
    assert codes(red.apply(state, 1, 1)) == ['fox']
    assert red.entries(state, 2) == []  # 2 is not lower than 1, and not higher than the start 4
    assert red.entries(state, None) == [2, 3]
    red.apply(state, 3, 6)
    assert red.score(state) == 3 + 1  # the outermost field of each side


def test_a_chain_with_steps_of_one_and_restarts() -> None:
    red = chain(step='one', restart=True)
    state = red.new_state()
    assert red.entries(state, 3) == [0] and red.entries(state, 2) == []
    assert red.entries(state, 4) == [0, 3]  # the start number may always be entered
    red.apply(state, 3, None)
    assert red.entries(state, 1) == [4]  # after an X anything
    assert chain(score='sum').score([3, 1, EMPTY, 6, EMPTY, EMPTY]) == 10


# ---------------------------------------------------------------- regions


def regions(**params: Any) -> RegionsArea:
    built = area(
        {
            'kind': 'regions',
            'cells': ['AAB', 'CBB', 'C.D'],
            'start': 'A',
            'region_bonuses': {'B': 'fox'},
            'column_points': [2, 3, 4],
            'count_points': [0, 1, 3, 6, 10],
            **params,
        }
    )
    assert isinstance(built, RegionsArea)
    return built


def test_regions_grow_from_the_start_and_take_a_die_at_least_their_size() -> None:
    red = regions()
    state = red.new_state()
    a, b, c, d = (red.anchor[x] for x in 'ABCD')
    assert red.entries(state, 6) == [a] and red.entries(state, 1) == []
    red.apply(state, a, 2)
    assert red.entries(state, 2) == [c] and red.entries(state, 3) == [b, c]  # B has 3 fields
    assert codes(red.apply(state, b, None)) == ['fox']  # an X marks any open region
    assert all(state[f] == CROSS for f in red.cells_of['B'])
    assert red.open_regions(state) == ['C', 'D']
    assert red.score(state) == 3 + 3  # two regions; the middle column (A, B) is complete
    red.apply(state, d, 1)
    red.apply(state, c, 2)
    assert red.score(state) == 2 + 3 + 4 + 10


def test_regions_must_be_connected() -> None:
    with pytest.raises(SheetError, match='connected'):
        regions(cells=['ABA', 'CCC'])
    with pytest.raises(SheetError, match='start'):
        regions(start='Z')


# ---------------------------------------------------------------- ? bonuses


def test_any_bonus_places_every_number_in_a_track_and_each_field_once_in_a_grid() -> None:
    sheet = make(
        [
            {'id': 'red', 'kind': 'track', 'dice': ['red'], 'order': 'increasing', 'fields': [{}, {}]},
            {'id': 'blue', 'kind': 'grid', 'dice': ['blue'], 'cells': [[1, 2], [2, 6]]},
        ]
    )
    areas = build_areas(sheet)
    state = {area_id: a.new_state() for area_id, a in areas.items()}
    state['red'][0] = 4
    found = placements(areas, state, parse_bonus('?:red|blue'))
    assert found == [('red', 1, 5), ('red', 1, 6), ('blue', 0, 1), ('blue', 1, 2), ('blue', 2, 2), ('blue', 3, 6)]


def test_any_bonus_in_a_game_names_its_number() -> None:
    sheet = make(
        [
            {'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}, {}]},
            {'id': 'blue', 'kind': 'grid', 'dice': ['blue'], 'cells': [[1, 2]]},
        ],
        gifts={'1': ['?:red|blue']},
    )
    game = Game(sheet, 1, dice=ScriptedDice([roll(red=1, blue=1, white=1)]), log=True)
    point = game.start()
    assert point is not None and point.kind is DecisionKind.BONUS
    legal = game.legal_actions(0)
    assert Action.place('red', 0, 6) in legal and Action.place('blue', 1) in legal
    assert len(legal) == 6 + 2
    assert Action.place('red', 0, 6).encode() == ['place', 'red', 0, 6]
    assert Action.decode(['place', 'red', 0, 6]) == Action.place('red', 0, 6)
    game.step({0: Action.place('red', 0, 6)})
    assert game.players[0].areas['red'] == [6, EMPTY]


# ---------------------------------------------------------------- action tracks


def test_the_last_slot_of_a_track_earns_its_bonus_once() -> None:
    sheet = make(
        [{'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}]}],
        actions={'reroll': {'slots': 2, 'bonus': 'fox'}},
        gifts={'1': ['reroll', 'reroll', 'reroll']},
    )
    game = Game(sheet, 1, dice=ScriptedDice([roll(red=1, blue=1, white=1)]), log=True)
    game.start()
    assert game.players[0].foxes == 1 and game.players[0].earned['reroll'] == 2
    kinds = [e.kind for e in game.events or ()]
    assert kinds.count('track_bonus') == 1 and kinds.index('track_bonus') == kinds.index('unlock') + 2


def test_a_track_bonus_to_place_is_a_decision() -> None:
    sheet = make(
        [{'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}]}],
        actions={'reroll': {'slots': 1, 'bonus': '?:red'}},
        gifts={'1': ['reroll']},
    )
    game = Game(sheet, 1, dice=ScriptedDice([roll(red=1, blue=1, white=1)]))
    point = game.start()
    assert point is not None and point.kind is DecisionKind.BONUS and len(game.legal_actions(0)) == 6


RETURNING = make(
    [
        {'id': 'red', 'kind': 'track', 'dice': ['red'], 'fields': [{}, {}, {}]},
        {'id': 'blue', 'kind': 'track', 'dice': ['blue'], 'fields': [{}, {}, {}]},
    ],
    actions={'reroll': 7, 'return': 3},
    gifts={'1': ['return']},
)


def test_returning_a_die_from_the_platter_before_the_next_roll() -> None:
    game = Game(RETURNING, 2, dice=ScriptedDice([roll(red=4, blue=2, white=1), roll(blue=5)]), log=True)
    game.start()
    game.step({0: Action.pick('red', 'red', 0)})
    assert set(game.dice_at(PLATTER)) == {'white', 'blue'}
    decision = game.decision
    assert decision is not None and decision.kind is DecisionKind.RETURN and decision.seats == (0,)
    assert set(game.legal_actions(0)) == {Action.return_die('blue'), Action.return_die('white'), SKIP}
    game.step({0: Action.return_die('blue')})
    assert game.players[0].used['return'] == 1 and game.values['blue'] == 5
    assert game.players[0].areas['blue'] == [5, EMPTY, EMPTY]  # rolled again, and its only move taken
    assert game.decision is not None and game.decision.kind is DecisionKind.PASSIVE_PICK
    assert game.dice_at(PLATTER) == ['white']
    assert 'returns the blue die' in '\n'.join(game.log or ())
    assert Action.decode(Action.return_die('blue').encode()) == Action.return_die('blue')


def test_no_return_ends_the_turn_when_no_die_is_left() -> None:
    game = Game(RETURNING, 2, dice=ScriptedDice([roll(red=4, blue=2, white=1)]))
    game.start()
    game.step({0: Action.pick('red', 'red', 0)})
    game.step({0: SKIP})
    assert game.decision is not None and game.decision.kind is DecisionKind.PASSIVE_PICK
    assert game.players[0].used['return'] == 0 and len(game.rolls) == 1


def test_no_return_decision_without_a_return_or_without_platter_dice() -> None:
    game = Game(RETURNING, 2, dice=ScriptedDice([roll(red=1, blue=2, white=3), roll(blue=4, white=5)]))
    game.start()
    game.step({0: Action.pick('red', 'red', 0)})  # the lowest die: nothing goes to the platter
    assert game.decision is not None and game.decision.kind is DecisionKind.ACTIVE_PICK
    assert game.location['red'] != POOL


# ---------------------------------------------------------------- the environment


def test_the_action_space_grows_only_for_sheets_that_need_it() -> None:
    assert ActionSpace(load_sheet()).n == 395
    mosaik, zickzack = load_sheet('mosaik'), load_sheet('zickzack')
    plain = ActionSpace(mosaik)
    fields = len(plain.fields)
    assert not any(a.kind is ActionKind.RETURN for a in plain.actions)
    assert any(a.kind is ActionKind.PLACE and a.value is not None for a in plain.actions)
    space = ActionSpace(zickzack)
    assert sum(1 for a in space.actions if a.kind is ActionKind.RETURN) == len(zickzack.dice)
    assert space.n > 6 * len(space.fields) + len(space.fields) + 3 and fields > 0


@pytest.mark.parametrize('sheet_id', ['mosaik', 'zickzack'])
def test_games_on_the_new_sheets_encode_fork_and_replay(sheet_id: str) -> None:
    sheet = load_sheet(sheet_id)
    space, encoder = ActionSpace(sheet), FlatEncoder(sheet)
    agents = [build_agent('heuristic'), build_agent('random')]
    for seat, agent in enumerate(agents):
        agent.reset(seat)
    game = Game(sheet, 2, seed=5)
    point, kinds, step = game.start(), set(), 0
    while point is not None:
        kinds.add(point.kind)
        moves = {}
        for seat in point.seats:
            obs = game.observe(seat)
            assert sum(space.mask(obs.legal)) == len(obs.legal)
            assert list(encoder.encode(game, seat)) == list(encoder.encode_observation(obs))
            moves[seat] = agents[seat].decide(obs)
        if step % 9 == 0:
            fork = game.fork()
            assert all(fork.legal_actions(s) == game.legal_actions(s) for s in point.seats)
        point, step = game.step(moves), step + 1
    assert {DecisionKind.ACTIVE_PICK, DecisionKind.PASSIVE_PICK, DecisionKind.BONUS} <= kinds


@pytest.mark.parametrize('sheet_id', ['mosaik', 'zickzack'])
def test_records_on_the_new_sheets_replay(sheet_id: str) -> None:
    sheet = load_sheet(sheet_id)
    agents = [build_agent('heuristic'), build_agent('greedy')]
    for seat, agent in enumerate(agents):
        agent.reset(seat)

    def policy(game: Game, decision: Any) -> dict[int, Action]:
        return {seat: agents[seat].decide(game.observe(seat)) for seat in decision.seats}

    record = play_and_record(Game(sheet, 2, seed=11), policy, sheet_id)
    again = GameRecord.from_json(record.to_json()).replay()
    assert [s.total for s in again.scores()] == record.totals


# ---------------------------------------------------------------- the bundled sheets


@pytest.mark.parametrize('sheet_id', ['mosaik', 'zickzack'])
def test_the_new_sheets_reward_better_play(sheet_id: str) -> None:
    sheet = load_sheet(sheet_id)
    means = {}
    for name in ('random', 'heuristic'):
        totals = []
        for seed in range(4):
            agent = build_agent(name)
            agent.reset(seed)
            game = Game(sheet, 1, seed=seed)
            point = game.start()
            while point is not None:
                point = game.step({0: agent.decide(game.observe(0))})
            totals.append(game.scores()[0].total)
        means[name] = sum(totals) / len(totals)
    assert means['heuristic'] > means['random'] + 50


# ---------------------------------------------------------------- playing them


def test_the_menu_offers_each_sheet_with_the_agents_made_for_it() -> None:
    sheets = {s['id']: s for s in menu_options()['sheets']}
    assert {'ganz_schoen_clever', 'mosaik', 'zickzack'} <= set(sheets) and sheets['mosaik']['name'] == 'Mosaik'
    assert 'grid' in sheets['ganz_schoen_clever']['agents'] and 'grid' not in sheets['mosaik']['agents']
    assert 'heuristic' in sheets['zickzack']['agents'] and not AGENTS['neural'].plays('zickzack')
    assert sheets['ganz_schoen_clever']['rated'] and not sheets['mosaik']['rated']
    with pytest.raises(ConfigError, match='cannot play'):
        HumanSession(GameConfig(seats=['human', 'track'], sheet='mosaik'))


def test_a_solo_game_on_a_new_sheet_has_no_rulebook_scale_and_earns_no_achievements() -> None:
    session = HumanSession(GameConfig(seats=['human'], seed=1, sheet='zickzack'))
    while not session.done:
        session.act(0)
    result = session.result()
    assert result is not None and 'solo' not in result
    saved = session.saved()
    assert saved['config']['sheet'] == 'zickzack' and not counts(saved)
    assert counts({**saved, 'config': {**saved['config'], 'sheet': 'ganz_schoen_clever'}})


def test_the_human_returns_dice_and_names_numbers() -> None:
    session = HumanSession(GameConfig(seats=['human', 'heuristic'], seed=2, sheet='zickzack'))
    seen: set[str] = set()
    while not session.done:
        state = session.state()
        kinds = {a['kind'] for a in state['actions']}
        if 'return' in kinds:
            seen.add('return')
            back = next(a for a in state['actions'] if a['kind'] == 'return')
            assert back['die'] and back['text'].startswith('Bring back')
            session.act(back['index'])
            continue
        numbered = [a for a in state['actions'] if 'number' in a]
        if numbered:
            seen.add('number')
            assert numbered[0]['text'].split(' ')[0] in ('a', 'an')
        session.act(len(state['actions']) - 1)
    assert seen == {'return', 'number'}


def test_moves_and_events_of_the_new_mechanics_in_words() -> None:
    game = Game(RETURNING, 2, dice=ScriptedDice([roll(red=4, blue=2, white=1)]), log=True)
    game.start()
    game.step({0: Action.pick('red', 'red', 0)})
    assert english(move_message(game, 0, Action.return_die('blue'))) == (
        'Bring back blue 2 from the platter to roll it (1 left)'
    )
    assert english(move_message(game, 0, SKIP)) == 'Bring back no die'
    de = Translator('de')
    names = ['Ana', 'Ben']
    returned = Event('return', 0, {'die': 'blue'})
    assert de.render(event_message(returned, game.areas, names)) == 'Ana: holt Blau vom Tablett zurück'
    full = Event('track_bonus', 0, {'action': 'reroll', 'bonus': '?:red'})
    assert english(event_message(full, game.areas, names)) == 'Ana: the rerolls track is full: any number in red'


def test_the_sheet_drawing_shows_circles_lost_fields_and_shaded_regions() -> None:
    sheet = load_sheet('mosaik')
    game = Game(sheet, 1, seed=0)
    player = game.players[0]
    player.areas['turquoise'][0] = CIRCLE
    player.areas['grey'][0] = STRUCK
    svg = sheet_svg(sheet, game.areas, game.observe(0).own, Translator('en'))
    assert '<circle class="mark"' in svg and 'opacity="0.18"' in svg
    assert '>4</text>' in svg  # the chain's printed start number
    assert svg.count('data-area="red" data-field=') == 30


def test_the_heuristic_uses_returns() -> None:
    sheet = load_sheet('zickzack')
    returned = 0
    for seed in range(3):
        agent = build_agent('heuristic')
        agent.reset(seed)
        game = Game(sheet, 1, seed=seed)
        point = game.start()
        while point is not None:
            move = agent.decide(game.observe(0))
            returned += move.kind is ActionKind.RETURN
            point = game.step({0: move})
    assert returned > 0


def test_the_coach_rates_with_a_policy_that_plays_the_sheet() -> None:
    assert policy_for('greedy', 'mosaik') == 'greedy'
    assert policy_for('neural', 'mosaik') == 'heuristic' and policy_for(None, 'zickzack') == 'heuristic'


def test_the_cli_plays_the_new_sheets_with_fitting_agents() -> None:
    result = CliRunner().invoke(main, ['play', '-a', 'heuristic,greedy', '--sheet', 'mosaik', '-s', '1', '-q'])
    assert result.exit_code == 0 and 'turquoise' in result.output
    refused = CliRunner().invoke(main, ['play', '-a', 'grid', '--sheet', 'zickzack', '-q'])
    assert refused.exit_code != 0 and 'grid cannot play zickzack' in refused.output
