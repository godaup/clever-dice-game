"""Stepping a game, positions and forks: a fork at any decision continues exactly like the game."""

import pickle
from collections.abc import Sequence

import pytest

from clever.agents import RandomAgent, play_match
from clever.engine import Action, Game, GameRecord, IllegalAction, RandomDice, Roll, ScriptedDice, drive
from clever.sheets import load_sheet

SHEET = load_sheet()


class Counted:
    """Scripted dice that count the rolls served."""

    def __init__(self, rolls: list[Roll]) -> None:
        self.dice = ScriptedDice(rolls)
        self.count = 0

    def roll(self, dice: Sequence[str]) -> Roll:
        self.count += 1
        return self.dice.roll(dice)


def replayed(record: GameRecord) -> Game:
    """The record's game, started (not yet driven)."""
    return Game(SHEET, record.players, dice=ScriptedDice(record.rolls))


def finish(game: Game, decisions: list[dict[int, Action]]) -> Game:
    remaining = iter(decisions)
    drive(game, lambda g, d: next(remaining))
    assert next(remaining, None) is None
    return game


def sheets(game: Game) -> list[tuple[object, ...]]:
    return [(p.areas, p.foxes, p.earned, p.used) for p in game.players]


@pytest.mark.parametrize('players', [1, 2, 3, 4])
def test_a_fork_at_every_decision_continues_exactly(players: int) -> None:
    for seed in range(3):
        full, record = play_match([RandomAgent() for _ in range(players)], seed=seed)
        game = replayed(record)
        decision = game.start()
        for k, answer in enumerate(record.decisions):
            assert decision is not None
            source = Counted(record.rolls[len(game.rolls) :])
            fork = game.fork(dice=source)
            assert fork.decision == decision
            assert all(fork.observe(s) == game.observe(s) for s in range(players))
            if k % 3 == 0:  # every third time: a fork of the fork, one decision on
                if fork.step(answer) is not None:
                    fork = fork.fork(dice=ScriptedDice(record.rolls[len(game.rolls) + source.count :]))
                finish(fork, record.decisions[k + 1 :])
            else:
                finish(fork, record.decisions[k:])
            assert sheets(fork) == sheets(full)
            assert [s.total for s in fork.scores()] == record.totals
            decision = game.step(answer)
        assert decision is None and game.finished


def test_a_position_outlives_the_game_it_came_from() -> None:
    full, record = play_match([RandomAgent(), RandomAgent()], seed=4)
    game = replayed(record)
    decision = game.start()
    for answer in record.decisions[:10]:
        decision = game.step(answer)
    position, rolls_made = game.position(), len(game.rolls)
    finish(game, record.decisions[10:])  # the game goes on and ends
    fork = position.fork(dice=ScriptedDice(record.rolls[rolls_made:]))
    assert fork.decision == decision
    assert sheets(finish(fork, record.decisions[10:])) == sheets(full)


def test_forks_are_independent_and_reproducible() -> None:
    game = Game(SHEET, 3, seed=5)
    decision = game.start()
    assert decision is not None
    for _ in range(7):
        decision = game.step({s: game.legal[s][0] for s in decision.seats})
        assert decision is not None
    before = sheets(game)
    a, b, c = game.fork(seed=1), game.fork(seed=1), game.fork(seed=2)
    for fork in (a, b, c):
        agent = RandomAgent(0)
        drive(fork, lambda g, d: {s: agent.decide(g.observe(s)) for s in d.seats})
    assert sheets(a) == sheets(b) != sheets(c)
    assert sheets(game) == before  # the original is untouched
    assert game.fork(seed=1).fork(seed=1).decision == game.decision  # forks fork too


def test_a_position_is_a_picklable_value() -> None:
    game = Game(SHEET, 2, seed=6)
    game.start()
    position = pickle.loads(pickle.dumps(game.position()))
    assert position == game.position()
    assert position.fork(seed=0).decision == game.decision


def test_step_rejects_an_illegal_action_and_keeps_the_decision_open() -> None:
    game = Game(SHEET, 1, seed=7)
    decision = game.start()
    assert decision is not None
    illegal = Action.pick('yellow', 'orange', 5)
    with pytest.raises(IllegalAction):
        game.step({0: illegal})
    with pytest.raises(IllegalAction):
        game.step({})
    assert game.decision == decision
    assert game.step({0: game.legal[0][0]}) is not None  # still playable


def test_start_and_step_guard_their_use() -> None:
    game = Game(SHEET, 1, seed=8)
    with pytest.raises(RuntimeError, match='no open decision'):
        game.step({})
    with pytest.raises(RuntimeError, match='open decision'):
        game.position()
    game.start()
    with pytest.raises(RuntimeError, match='already started'):
        game.start()
    drive(game, lambda g, d: {s: g.legal[s][0] for s in d.seats})
    assert game.finished
    with pytest.raises(RuntimeError, match='no open decision'):
        game.step({})


def test_a_fork_takes_new_rolls_from_its_own_dice() -> None:
    game = Game(SHEET, 1, seed=9)
    game.start()
    fork = game.fork(dice=RandomDice(123))
    drive(fork, lambda g, d: {s: g.legal[s][-1] for s in d.seats})
    assert fork.finished and not game.finished
