"""Records, replay and determinism, plus rule invariants over many random games."""

import pytest

from clever.agents import RandomAgent, play_match
from clever.areas import CROSS, EMPTY, TrackArea
from clever.engine import Game, GameRecord

GAMES_PER_COUNT = 60


def check_invariants(game: Game) -> None:
    assert game.finished
    for player in game.players:
        for action, length in player.tracks.items():
            assert 0 <= player.used[action] <= player.earned[action] <= length
        assert 0 <= player.foxes <= 5
        for area_id, area in game.areas.items():
            state = player.areas[area_id]
            if isinstance(area, TrackArea):
                filled = area.filled(state)
                assert all(v != EMPTY for v in state[:filled]) and all(v == EMPTY for v in state[filled:])
                for f, v in enumerate(state[:filled]):
                    if v != CROSS:
                        assert v // area.multipliers[f] >= area.minimums[f]
                if area.increasing:
                    for previous, value in zip(state[: filled - 1], state[1:filled]):
                        assert previous == area.reset_after or value > previous
            else:
                assert set(state) <= {EMPTY, CROSS}
        score = player.score(game.areas)
        assert score.total == sum(score.areas.values()) + score.foxes * min(score.areas.values())


@pytest.mark.parametrize('players', [1, 2, 3, 4])
def test_random_games_keep_the_rules_and_replay(players: int) -> None:
    for seed in range(GAMES_PER_COUNT):
        game, record = play_match([RandomAgent() for _ in range(players)], seed=seed)
        check_invariants(game)
        restored = GameRecord.from_json(record.to_json())
        assert restored.digest() == record.digest()
        replayed = restored.replay()
        assert [p.areas for p in replayed.players] == [p.areas for p in game.players]
        assert [p.foxes for p in replayed.players] == [p.foxes for p in game.players]


def test_same_seed_same_game() -> None:
    a = play_match([RandomAgent(), RandomAgent()], seed=11)[1]
    b = play_match([RandomAgent(), RandomAgent()], seed=11)[1]
    c = play_match([RandomAgent(), RandomAgent()], seed=12)[1]
    assert a.digest() == b.digest() != c.digest()


# Pinned digests: update only for deliberate rule or agent changes.
GOLDEN = {1: '6370dbd56e23424a', 4: '471f73c570167dc0'}


@pytest.mark.parametrize('players', sorted(GOLDEN))
def test_golden_digest(players: int) -> None:
    record = play_match([RandomAgent() for _ in range(players)], seed=2026)[1]
    assert record.digest() == GOLDEN[players]


def test_replay_detects_a_tampered_record() -> None:
    record = play_match([RandomAgent(), RandomAgent()], seed=3)[1]
    record.totals = [t + 1 for t in record.totals]
    with pytest.raises(ValueError, match='differ'):
        record.replay()


def test_replay_detects_missing_rolls() -> None:
    record = play_match([RandomAgent()], seed=3)[1]
    record.rolls = record.rolls[:-1]
    with pytest.raises(ValueError, match='no more rolls'):
        record.replay()


def test_save_and_load(tmp_path) -> None:  # type: ignore[no-untyped-def]
    record = play_match([RandomAgent(), RandomAgent(), RandomAgent()], seed=8)[1]
    path = tmp_path / 'game.json'
    record.save(path)
    assert GameRecord.load(path).digest() == record.digest()


def test_observation_lists_own_sheet_first() -> None:
    game, _ = play_match([RandomAgent() for _ in range(3)], seed=1)
    obs = game.observe(2)
    assert [view.seat for view in obs.sheets] == [2, 0, 1]
    assert obs.seat_of(1) == 0
    assert obs.own.score.total == game.scores()[2].total
