"""Browser play: events, area layouts, the SVG sheet, the human session and the local server."""

from __future__ import annotations

import json
import random
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Any

import pytest

from clever.agents import RandomAgent, play_match
from clever.areas import EMPTY, FIELD_SLOT, NOTE_SLOT
from clever.engine import Game, GameRecord
from clever.engine.events import ENTER, FOX, Event, describe
from clever.play.server import make_server
from clever.play.session import ConfigError, GameConfig, HumanSession, menu_options, solo_rating
from clever.play.svg import bonus_text, sheet_svg
from clever.sheets import load_sheet, parse_bonus

SVG = '{http://www.w3.org/2000/svg}'


# ---------------------------------------------------------------- events


@pytest.mark.parametrize('players', [1, 2, 4])
def test_events_rebuild_every_sheet(players: int) -> None:
    game, _ = play_match([RandomAgent() for _ in range(players)], seed=players + 20, log=True)
    assert game.events is not None
    sheets = [{area_id: area.new_state() for area_id, area in game.areas.items()} for _ in range(players)]
    foxes = [0] * players
    for event in game.events:
        if event.kind == ENTER:
            assert event.seat is not None
            area = game.areas[event.data['area']]
            assert event.data['field'] in area.entries(sheets[event.seat][area.id], event.data['value'])
            area.apply(sheets[event.seat][area.id], event.data['field'], event.data['value'])
        elif event.kind == FOX:
            assert event.seat is not None
            foxes[event.seat] += 1
            assert event.data['foxes'] == foxes[event.seat]
    for seat, player in enumerate(game.players):
        assert sheets[seat] == player.areas
        assert foxes[seat] == player.foxes
    json.dumps([event.to_dict() for event in game.events])
    assert game.log == [describe(event, game.areas) for event in game.events]
    assert game.log[-1].startswith('Game over: ')


def test_games_without_log_keep_no_events() -> None:
    game, _ = play_match([RandomAgent()], seed=1)
    assert game.events is None and game.log is None


def test_unknown_event_kind() -> None:
    with pytest.raises(ValueError):
        describe(Event('nonsense', None, {}), {})


# ---------------------------------------------------------------- layouts and the SVG sheet


def test_layout_prints_every_field_once_without_overlaps() -> None:
    game = Game(load_sheet(), 1)
    for area in game.areas.values():
        slots = area.layout()
        assert sorted(s.field for s in slots if s.kind == FIELD_SLOT) == list(range(area.size))  # type: ignore
        cells = [(s.row, s.column) for s in slots if s.kind != NOTE_SLOT]
        assert len(cells) == len(set(cells)), area.id
        assert all(s.bonus is not None for s in slots if s.kind == 'bonus')


@pytest.mark.parametrize(
    'code, words',
    [
        ('X:blue', 'an X in blue'),
        ('X:yellow|blue|green', 'an X in yellow, blue or green'),
        ('6:orange|purple', 'a 6 in orange or purple'),
        ('4:orange', 'a 4 in orange'),
        ('fox', 'a fox'),
        ('reroll', 'a reroll'),
        ('extra_die', 'an extra die'),
        (['X:yellow|blue|green', '6:orange|purple'], 'an X in yellow, blue or green or a 6 in orange or purple'),
    ],
)
def test_bonus_text(code: Any, words: str) -> None:
    assert bonus_text(parse_bonus(code)) == words


def test_sheet_svg_marks_the_fields() -> None:
    game, _ = play_match([RandomAgent()], seed=8)
    view = game.observe(0).own
    root = ET.fromstring(sheet_svg(game.sheet, game.areas, view))
    fields = [g for g in root.iter(SVG + 'g') if 'field' in g.get('class', '').split()]
    assert len(fields) == sum(area.size for area in game.areas.values())
    filled = {(g.get('data-area'), int(g.get('data-field', -1))) for g in fields if 'filled' in g.get('class', '')}
    expected = {(a, f) for a, state in view.areas.items() for f, v in enumerate(state) if v != EMPTY}
    assert filled == expected and filled
    texts = ''.join(t.text or '' for t in root.iter(SVG + 'text'))
    assert f'Total {view.score.total}' in texts


# ---------------------------------------------------------------- the session


def test_solo_rating_bands() -> None:
    assert solo_rating(300) == {'band': 'over 280', 'words': 'Brilliant', 'level': 0}
    assert solo_rating(281)['level'] == 0
    assert solo_rating(280)['band'] == '260–280'
    assert solo_rating(259)['band'] == '240–259'
    assert solo_rating(200)['band'] == '200–219'
    assert solo_rating(139) == {'band': 'under 140', 'words': 'Keep practising', 'level': 8}
    assert solo_rating(0)['level'] == 8


@pytest.mark.parametrize(
    'data',
    [
        {'seats': ['heuristic', 'greedy']},
        {'seats': ['human', 'human']},
        {'seats': ['human'] + ['random'] * 4},
        {'seats': []},
        {'seats': ['human', 'nobody']},
        {'seats': ['human'], 'sheet': 'no_such_sheet'},
    ],
)
def test_session_rejects_bad_configs(data: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        HumanSession(GameConfig.from_dict(data))


@pytest.mark.parametrize('data', [{'seats': 'human'}, {'seats': ['human'], 'seed': 'abc'}])
def test_config_rejects_bad_values(data: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        GameConfig.from_dict(data)


def test_config_round_trip() -> None:
    config = GameConfig.from_dict({'seats': ['greedy', 'human'], 'seed': '12'})
    assert config.seed == 12 and GameConfig.from_dict(config.to_dict()) == config
    assert GameConfig.from_dict({'seed': ''}).seed is None


def _play(seats: list[str], seed: int, moves: int) -> tuple[HumanSession, list[dict[str, Any]]]:
    session = HumanSession(GameConfig(seats=seats, seed=seed))
    rng = random.Random(moves)
    states = []
    while not session.done:
        state = json.loads(json.dumps(session.state()))  # JSON-ready
        assert state['decision'] is not None and state['actions'] and state['result'] is None
        states.append(state)
        session.act(rng.randrange(len(state['actions'])))
    return session, states


@pytest.mark.parametrize('seats', [['human'], ['heuristic', 'human'], ['greedy', 'random', 'human', 'track']])
def test_session_plays_to_the_end_and_records(seats: list[str]) -> None:
    session, states = _play(seats, seed=5, moves=3)
    final = session.state()
    assert final['done'] and final['actions'] == [] and final['decision'] is None
    result = final['result']
    assert result['totals'] == [s['total'] for s in final['sheets']]
    assert ('solo' in result) == (len(seats) == 1)
    record = GameRecord.from_json(session.record().to_json())
    assert record.names[seats.index('human')] == 'You'
    replayed = record.replay()
    assert [s.total for s in replayed.scores()] == result['totals']
    seat = seats.index('human')
    for state in states:
        assert state['human'] == seat and len(state['sheets']) == len(seats)
        for action in state['actions']:
            assert action['text']


def test_session_is_deterministic_from_the_seed() -> None:
    first, _ = _play(['human', 'heuristic'], seed=9, moves=4)
    second, _ = _play(['human', 'heuristic'], seed=9, moves=4)
    assert first.record().digest() == second.record().digest()


def test_session_events_since_the_human_moved() -> None:
    session = HumanSession(GameConfig(seats=['human', 'greedy'], seed=3))
    opening = session.state()['events']
    assert opening[0] == {'kind': 'round', 'seat': None, 'round': 1, 'text': 'Round 1'}
    pick = next(a for a in session.state()['actions'] if a['kind'] == 'pick')
    session.act(pick['index'])
    events = session.state()['events']
    first = events[0]
    assert first['kind'] == 'enter' and first['seat'] == 0
    assert (first['area'], first['field']) == (pick['area'], pick['field'])


def test_session_rejects_illegal_moves() -> None:
    session = HumanSession(GameConfig(seats=['human'], seed=1))
    with pytest.raises(ConfigError):
        session.act(len(session.state()['actions']))
    with pytest.raises(ConfigError):
        session.act(-1)
    finished, _ = _play(['human'], seed=2, moves=1)
    with pytest.raises(ConfigError):
        finished.act(0)


def test_menu_options() -> None:
    options = menu_options()
    assert {'human', 'heuristic'} <= set(options['default']['seats'])
    assert any(agent['id'] == 'lookahead' for agent in options['agents'])
    assert len(options['scale']) == 9 and options['colors']['blue']


def test_agents_missing_a_requirement_are_not_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    from clever.agents import AGENTS, AgentSpec
    from clever.play import session as session_module

    spec = AgentSpec.of('oracle', 'no_such_module:Agent', requires=('no_such_module',))
    monkeypatch.setitem(AGENTS, 'oracle', spec)
    assert 'oracle' not in {agent['id'] for agent in menu_options()['agents']}
    assert 'oracle' not in session_module.offered_agents()
    with pytest.raises(ConfigError, match='unknown agent'):
        HumanSession(GameConfig(seats=['human', 'oracle']))


# ---------------------------------------------------------------- the server


@pytest.fixture()
def server() -> Iterator[str]:
    httpd = make_server(port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()
    httpd.server_close()


def _get(url: str) -> tuple[int, bytes, str]:
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.read(), response.headers.get('Content-Type', '')
    except urllib.error.HTTPError as err:
        return err.code, err.read(), err.headers.get('Content-Type', '')


def _post(url: str, body: Any, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers if headers is not None else {'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_server_serves_the_page_and_plays(server: str) -> None:
    status, page, kind = _get(server + '/')
    assert status == 200 and kind.startswith('text/html') and b'<svg' not in page[:100]
    assert _get(server + '/favicon.svg')[2] == 'image/svg+xml'
    status, body, _ = _get(server + '/api/options')
    assert status == 200 and json.loads(body)['max_players'] == 4
    assert json.loads(_get(server + '/api/state')[1]) == {'state': None}
    assert _get(server + '/api/record')[0] == 404
    assert _post(server + '/api/act', {'index': 0})[0] == 400  # no game yet

    status, data = _post(server + '/api/new', {'seats': ['human'], 'seed': 4})
    assert status == 200 and data['state']['seed'] == 4
    while not data['state']['done']:
        status, data = _post(server + '/api/act', {'index': 0})
        assert status == 200
    assert data['state']['result']['solo']['words']
    status, body, _ = _get(server + '/api/record')
    record = GameRecord.from_json(body.decode())
    assert [s.total for s in record.replay().scores()] == data['state']['result']['totals']


def test_server_refuses_foreign_and_bad_requests(server: str) -> None:
    assert _post(server + '/api/new', {'seats': ['human']}, headers={'Content-Type': 'text/plain'})[0] == 403
    foreign = {'Content-Type': 'application/json', 'Host': 'example.com'}
    assert _post(server + '/api/new', {'seats': ['human']}, headers=foreign)[0] == 403
    status, data = _post(server + '/api/new', {'seats': ['nobody']})
    assert status == 400 and 'human' in data['error']
    assert _post(server + '/api/new', ['human'])[0] == 400
    assert _post(server + '/api/nothing', {})[0] == 404
    assert _get(server + '/nothing')[0] == 404
    assert _post(server + '/api/new', {'seats': ['human'], 'seed': 1})[0] == 200
    assert _post(server + '/api/act', {'index': 999})[0] == 400
