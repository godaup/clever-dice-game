"""The review: the table at every recorded decision of a game (clever.play.review) and its routes."""

from __future__ import annotations

import json
import random
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from clever.engine import Action
from clever.i18n import Translator
from clever.play.review import Review, target
from clever.play.server import make_server
from clever.play.session import GameConfig, HumanSession
from tests.test_play import _get, _play_out, _post


def _session(
    seats: list[str], sheet: str = 'ganz_schoen_clever', seed: int = 4, until: int | None = None
) -> HumanSession:
    """A game with random moves for the human, played to the end or to ``until`` decisions."""
    session = HumanSession(GameConfig(seats=seats, seed=seed, sheet=sheet))
    rng = random.Random(seed)
    while not session.done and (until is None or len(session.decisions) < until):
        session.act(rng.randrange(len(session.game.legal[session.human])))
    return session


def _review(session: HumanSession, t: Translator | None = None) -> Review:
    t = t or Translator('en')
    return Review(session.record(), session.display_names(t), session.config.seats, session.human)


@pytest.mark.parametrize(
    'seats, sheet',
    [
        (['human'], 'ganz_schoen_clever'),
        (['heuristic', 'human'], 'ganz_schoen_clever'),
        (['greedy', 'random', 'human', 'heuristic'], 'ganz_schoen_clever'),
        (['human', 'heuristic'], 'zickzack'),
        (['human'], 'mosaik'),
    ],
)
def test_every_frame_shows_the_table_at_its_decision(seats: list[str], sheet: str) -> None:
    session = _session(seats, sheet)
    review = _review(session)
    record = session.record()
    timeline = review.timeline()
    assert review.steps == len(record.decisions) == len(timeline['steps'])
    assert timeline['finished'] and timeline['totals'] == record.totals
    assert [p['agent'] for p in timeline['players']] == seats and timeline['seat'] == session.human
    previous: dict[str, Any] | None = None
    for k in range(review.steps + 1):
        frame = json.loads(json.dumps(review.frame(k)))  # JSON-ready
        assert frame['step'] == k and frame['steps'] == review.steps
        assert [s['seat'] for s in frame['sheets']] == list(range(len(seats)))
        if k < review.steps:
            step = timeline['steps'][k]
            assert frame['moves'] == step['moves'] and frame['round'] == step['round'] and frame['kind'] == step['kind']
            assert sorted(m['seat'] for m in step['moves']) == sorted(record.decisions[k]) == frame['seats']
            assert all(m['text'] and m['move'] == record.decisions[k][m['seat']].encode() for m in step['moves'])
        if previous is not None:  # every field the decision before entered is marked as changed
            changed = {(seat, area, field) for seat, area, field in frame['changed']}
            for move in previous['moves']:
                if 'field' in move:
                    assert (move['seat'], move['area'], move['field']) in changed
            assert frame['events']
        previous = frame
    end = review.frame(review.steps)
    assert end['finished'] and end['moves'] == [] and end['kind'] is None
    assert end['totals'] == record.totals == [s['total'] for s in end['sheets']]
    assert end['ranks'] == session.game.ranks()


def test_the_first_frame_and_an_unfinished_game() -> None:
    session = _session(['heuristic', 'human'], until=9)
    review = _review(session)
    first = review.frame(0)
    assert first['round'] == 1 and first['events'] and not first['finished']
    assert first['changed'] == [] and all(s['total'] == 0 for s in first['sheets'])
    last = review.frame(review.steps)
    assert not last['finished'] and last['ranks'] is None and last['moves'] == []
    assert last['totals'] == [s.total for s in session.game.scores()]
    for bad in (-1, review.steps + 1):
        with pytest.raises(ValueError, match='no step'):
            review.frame(bad)
    with pytest.raises(ValueError, match='names'):
        Review(session.record(), ['one'])


def test_frames_speak_the_language_asked_for() -> None:
    session = _session(['human', 'greedy'], seed=2)
    german = _review(session, Translator('de'))
    frame = german.frame(3, Translator('de'))
    assert 'Du' in [s['name'] for s in frame['sheets']]
    assert any('Runde' in e or 'Wurf' in e for e in german.frame(0, Translator('de'))['events'])
    assert {d['name'] for d in frame['dice']} <= {'Weiß', 'Gelb', 'Blau', 'Grün', 'Orange', 'Lila'}


def test_target() -> None:
    assert target(Action.pick('white', 'yellow', 3)) == {'kind': 'pick', 'die': 'white', 'area': 'yellow', 'field': 3}
    assert target(Action.place('pink', 2, 5)) == {'kind': 'place', 'area': 'pink', 'field': 2, 'number': 5}
    assert target(Action.return_die('green')) == {'kind': 'return', 'die': 'green'}
    assert target(Action.decode(['reroll'])) == {'kind': 'reroll'}


@pytest.fixture()
def server() -> Iterator[str]:
    httpd = make_server(port=0, store=None, policy='greedy', samples=3, processes=1)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()
    httpd.server_close()


def test_the_review_routes(server: str) -> None:
    assert _get(server + '/api/review')[0] == 400  # no game yet
    _, data = _post(server + '/api/new', {'seats': ['greedy', 'human'], 'seed': 3})
    moves = json.loads(_get(server + '/api/review')[1])['steps']  # a game under way
    assert len(moves) == len(json.loads(_get(server + '/api/record')[1])['decisions'])
    _play_out(server, data)
    timeline = json.loads(_get(server + '/api/review?lang=de')[1])
    assert timeline['finished'] and timeline['players'][1]['name'] == 'Du'
    status, body, kind = _get(server + f'/api/review/frame?step={len(timeline["steps"])}')
    assert status == 200 and kind.startswith('application/json') and json.loads(body)['finished']
    for bad in ('', 'x', '-1', '9999'):
        assert _get(server + f'/api/review/frame?step={bad}')[0] == 400
