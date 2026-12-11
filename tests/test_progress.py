"""The player's progress: saved games, the Elo rating and achievements."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from clever.play.achievements import ACHIEVEMENTS, BY_ID, POINTS, achievements, earned, score
from clever.play.rating import (
    AGENT_ELO,
    DEFAULT_AGENT_ELO,
    K_PROVISIONAL,
    START,
    RatedGame,
    agent_elo,
    expected,
    fit,
    pairwise,
    player_history,
    rated_game,
    search_elo,
    update,
)
from clever.play.session import ConfigError, GameConfig, HumanSession
from clever.storage import HOME_VARIABLE, SCHEMA, StorageError, Store, home, new_id

# ---------------------------------------------------------------- storage


def test_store_saves_lists_loads_and_deletes(tmp_path: Path) -> None:
    store = Store(tmp_path)
    assert store.list_games() == []
    first, second = new_id(), new_id()
    assert first != second and first[:8].isdigit()
    # games listed in the order they were created (ids made in the same millisecond may not sort)
    store.save_game({'id': second, 'note': 'b', 'created': '2026-12-10T10:00:01.000+00:00'})
    store.save_game({'id': first, 'record': {'big': 1}, 'analysis': {'big': 2}, 'note': 'a'})
    store.save_game({**store.load_game(first), 'created': '2026-12-10T10:00:00.000+00:00'})
    loaded = store.load_game(first)
    assert loaded['schema'] == SCHEMA and loaded['created'] and loaded['record'] == {'big': 1}
    listed = store.list_games()
    assert [g['id'] for g in listed] == [first, second]
    assert 'record' not in listed[0] and 'analysis' not in listed[0] and listed[0]['note'] == 'a'
    created = loaded['created']
    store.save_game({**loaded, 'note': 'changed'})
    again = store.load_game(first)
    assert again['created'] == created and again['note'] == 'changed'
    store.delete_game(first)
    assert [g['id'] for g in store.list_games()] == [second]
    assert list(tmp_path.glob('games/*.tmp')) == []  # written atomically


def test_store_rejects_bad_ids_and_skips_unreadable_files(tmp_path: Path) -> None:
    store = Store(tmp_path)
    for bad in ('../etc/passwd', '', 'a b', 'x' * 65):
        with pytest.raises(StorageError):
            store.load_game(bad)
    with pytest.raises(StorageError, match='no saved game'):
        store.load_game('missing')
    with pytest.raises(StorageError, match='no saved game'):
        store.delete_game('missing')
    (tmp_path / 'games').mkdir()
    (tmp_path / 'games' / 'broken.json').write_text('{not json')
    (tmp_path / 'games' / 'old.json').write_text(json.dumps({'id': 'old', 'schema': 0}))
    assert store.list_games() == []
    with pytest.raises(StorageError, match='unknown format'):
        store.load_game('old')


def test_home_follows_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HOME_VARIABLE, str(tmp_path))
    assert home() == tmp_path and Store().games_dir == tmp_path / 'games'


# ---------------------------------------------------------------- saving a session


def _finish(session: HumanSession, seed: int = 0) -> None:
    rng = random.Random(seed)
    while not session.done:
        session.act(rng.randrange(len(session.game.legal[session.human])))


@pytest.mark.parametrize('seats', [['human'], ['greedy', 'human', 'grid']])
def test_a_saved_game_resumes_where_it_stopped(seats: list[str]) -> None:
    session = HumanSession(GameConfig(seats=seats, seed=11))
    rng = random.Random(1)
    for _ in range(9):
        session.act(rng.randrange(len(session.game.legal[session.human])))
    saved = json.loads(json.dumps(session.saved()))  # as the store keeps it
    assert not saved['finished'] and saved['progress']['round'] >= 1 and saved['result'] is None
    restored = HumanSession.restore(saved)
    assert restored.id == session.id and restored.created == session.created
    assert restored.state() == session.state()
    for game in (session, restored):
        _finish(game, seed=2)
    assert restored.record().digest() == session.record().digest()  # the same game from here on
    final = restored.saved()
    assert final['finished'] and final['finished_at'] and final['progress'] is None


def test_a_restored_game_goes_on_the_same_way_every_time() -> None:
    session = HumanSession(GameConfig(seats=['random', 'human', 'heuristic'], seed=12))
    for _ in range(6):
        session.act(0)
    saved = json.loads(json.dumps(session.saved()))
    first, second = HumanSession.restore(saved), HumanSession.restore(saved)
    for game in (first, second):
        _finish(game, seed=3)
    assert first.record().digest() == second.record().digest()


def test_restoring_checks_the_saved_game() -> None:
    session = HumanSession(GameConfig(seats=['human', 'greedy'], seed=4))
    session.act(0)
    saved = session.saved()
    with pytest.raises(ConfigError, match='cannot be read'):
        HumanSession.restore({**saved, 'record': {'format': 99}})
    tampered = json.loads(json.dumps(saved))
    tampered['record']['decisions'][0] = {'1': ['pick', 'white', 'yellow', 0]}  # the wrong seat
    with pytest.raises(ConfigError, match='no longer matches'):
        HumanSession.restore(tampered)
    other_dice = {**saved, 'config': {**saved['config'], 'seed': 5}}
    with pytest.raises(ConfigError, match='no longer matches'):
        HumanSession.restore(other_dice)


def test_the_result_holds_the_facts_achievements_read() -> None:
    session = HumanSession(GameConfig(seats=['human', 'heuristic'], seed=6))
    _finish(session)
    result = session.result()
    assert result is not None
    scores = session.game.scores()
    assert result['totals'] == [s.total for s in scores] and sorted(result['ranks']) in ([1, 2], [1, 1])
    assert result['areas'][1] == dict(scores[1].areas) and result['foxes'][1] == scores[1].foxes
    assert set(result['sizes']) == set(session.game.areas) and result['sizes']['blue'] == 11
    assert all(0 <= result['filled'][0][a] <= result['sizes'][a] for a in result['sizes'])
    assert result['used'][0]['reroll'] <= result['earned'][0]['reroll']
    assert 'solo' not in result


# ---------------------------------------------------------------- the rating


def test_elo_basics() -> None:
    assert expected(1500, 1500) == 0.5 and expected(1900, 1500) == pytest.approx(10 / 11)
    assert pairwise([2, 1, 2], 0) == [(1, 0.0), (2, 0.5)]
    assert agent_elo('neural') == AGENT_ELO['neural'] and agent_elo('neural:x.pt') == DEFAULT_AGENT_ELO
    assert AGENT_ELO['random'] == 1000 and AGENT_ELO['neural'] > AGENT_ELO['lookahead'] > AGENT_ELO['greedy']
    win = RatedGame('a', (1, 2), 0, ('', 'random'))
    gain = update(START, win, 0) - START
    assert 0 < gain < K_PROVISIONAL * 0.1  # an expected win against a weak agent gains little
    loss = RatedGame('b', (2, 1), 0, ('', 'neural'))
    assert START - update(START, loss, 0) < 1  # nor does an expected loss cost much
    assert search_elo(2600, 0.5) == 2600 and search_elo(2600, 0.6) > 2600


def test_which_games_are_rated() -> None:
    base = {'id': 'g', 'finished': True, 'human': 1, 'hints': 0, 'result': {'ranks': [2, 1]}}
    base['players'] = [{'name': 'heuristic', 'agent': 'heuristic'}, {'name': 'You', 'agent': 'human'}]
    rated = rated_game(base)
    assert rated == RatedGame('g', (2, 1), 1, ('heuristic', ''))
    assert rated_game({**base, 'finished': False}) is None
    assert rated_game({**base, 'hints': 2}) is None
    assert rated_game({**base, 'players': [{'name': 'You', 'agent': 'human'}]}) is None  # solo
    assert rated_game({**base, 'config': {'sheet': 'mosaik'}}) is None  # the ratings are the first sheet's
    assert rated_game({**base, 'config': {'sheet': 'ganz_schoen_clever'}}) == rated
    history = player_history([rated, rated])
    assert [p.games for p in history] == [1, 2] and history[1].before == history[0].after > START


def test_fit_recovers_known_strengths() -> None:
    rng = random.Random(0)
    true = {'random': 1000.0, 'mid': 1400.0, 'top': 1800.0}
    results = []
    for _ in range(3000):
        lineup = rng.sample(list(true), 2)
        p = expected(true[lineup[0]], true[lineup[1]])
        results.append((lineup, [1, 2] if rng.random() < p else [2, 1]))
    fitted = fit(results)
    assert fitted['random'] == 1000
    assert fitted['mid'] == pytest.approx(1400, abs=60) and fitted['top'] == pytest.approx(1800, abs=80)


# ---------------------------------------------------------------- achievements


def _game(id_: str, players: list[str], totals: list[int], **result: Any) -> dict[str, Any]:
    ranks = [1 + sum(other > total for other in totals) for total in totals]
    n = len(players)
    full = {
        'totals': totals,
        'ranks': ranks,
        'areas': [{'yellow': 20, 'blue': 30, 'green': 30, 'orange': 40, 'purple': 25}] * n,
        'foxes': [2] * n,
        'fox_value': [20] * n,
        'filled': [{'yellow': 5, 'blue': 4, 'green': 3, 'orange': 6, 'purple': 6}] * n,
        'sizes': {'yellow': 12, 'blue': 11, 'green': 11, 'orange': 11, 'purple': 11},
        'earned': [{'reroll': 3, 'extra_die': 3}] * n,
        'used': [{'reroll': 1, 'extra_die': 3}] * n,
    }
    full.update(result)
    return {
        'id': id_,
        'finished': True,
        'finished_at': f'2026-12-{id_}',
        'human': 0,
        'hints': 0,
        'players': [{'name': p, 'agent': p} for p in players],
        'result': full,
    }


def test_feats_read_the_result() -> None:
    solo = _game('01', ['human'], [265])
    assert set(earned(solo)) >= {'solo-first', 'solo-200', 'solo-240', 'solo-260', 'all-rounder'}
    assert 'solo-281' not in earned(solo) and 'table-win' not in earned(solo)
    win = _game('02', ['human', 'lookahead', 'neural', 'random'], [180, 120, 179, 50])
    assert {'table-win', 'table-full', 'beat-lookahead', 'beat-network', 'photo-finish'} <= set(earned(win))
    assert 'beat-search' not in earned(win) and 'landslide' not in earned(win)
    foxes = _game('03', ['human'], [150], foxes=[5], fox_value=[18], filled=[{'yellow': 12}])
    assert {'five-foxes', 'fox-points', 'full-yellow'} <= set(earned(foxes))
    tidy = _game('04', ['human'], [150], used=[{'reroll': 3, 'extra_die': 3}])
    assert 'no-waste' in earned(tidy) and 'no-waste' not in earned(solo)
    steady = _game('05', ['human'], [230], used=[{'reroll': 0, 'extra_die': 3}])
    assert 'solo-steady' in earned(steady)
    assert earned({**win, 'hints': 1}) == [] and earned({**win, 'finished': False}) == []


def test_achievements_over_a_career() -> None:
    games = [_game(f'{i:02}', ['human'], [225]) for i in range(1, 6)]
    games.insert(2, _game('09', ['human', 'random'], [100, 50]))  # a table game does not break the streak
    entries = {e['id']: e for e in achievements(games, {'09': 1820.0})}
    assert entries['consistent']['earned']['game'] == '05' and entries['consistent']['progress'] == 5
    assert entries['solo-200']['count'] == 5 and entries['solo-200']['earned']['game'] == '01'
    assert entries['games-10']['progress'] == 6 and entries['games-10']['earned'] is None
    assert entries['rating-1800']['earned']['game'] == '09' and entries['rating-2200']['progress'] == 1820
    assert entries['seen-them-all']['progress'] == 1 and entries['seen-them-all']['goal'] == 9
    assert score(list(entries.values())) == sum(POINTS[e['tier']] for e in entries.values() if e['earned'])
    coached = [{**g, 'hints': 1} for g in games]
    assert all(e['earned'] is None for e in achievements(coached))


def test_every_achievement_is_well_formed() -> None:
    assert len(BY_ID) == len(ACHIEVEMENTS)
    for a in ACHIEVEMENTS:
        assert (a.check is None) != (a.career is None) and a.tier in POINTS and a.icon
        assert a.description.endswith('.') and a.name[0].isupper()
