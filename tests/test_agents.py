"""Agents: the registry, the clock, the value function, the baselines, search and the benchmark."""

import pickle
import statistics
from pathlib import Path

import pytest

from clever.agents import (
    AGENTS,
    AgentSpec,
    Clock,
    Evaluator,
    GreedyAgent,
    HeuristicAgent,
    build_agent,
    play_match,
    resolve_agent,
)
from clever.agents.bench import mean_interval, run_bench, run_solo, wilson_interval
from clever.agents.value import own_sheet, round_parts
from clever.agents.valued import placement_value
from clever.engine import ActionKind, DecisionKind, DecisionPoint, Game, Observation, drive
from clever.sheets import load_sheet, parse_bonus

SHEET = load_sheet()


def observations(players: int, seed: int, agent: str = 'random') -> list[Observation]:
    """Every observation of the deciding seats in one game, in order (the agents seeded too)."""
    agents = [build_agent(agent) for _ in range(players)]
    for seat, each in enumerate(agents):
        each.reset(seed * 10 + seat)
    seen: list[Observation] = []

    def policy(game: Game, decision: DecisionPoint) -> dict:  # type: ignore[type-arg]
        answer = {}
        for seat in decision.seats:
            obs = game.observe(seat, agents[seat].needs_position)
            seen.append(obs)
            answer[seat] = agents[seat].decide(obs)
        return answer

    drive(Game(SHEET, players, seed=seed), policy)
    return seen


# ---------------------------------------------------------------------- registry and play


@pytest.mark.parametrize('name', sorted(name for name, spec in AGENTS.items() if not spec.requires))  # neural: test_ml
@pytest.mark.parametrize('players', [1, 3])
def test_every_agent_plays_whole_games_reproducibly(name: str, players: int) -> None:
    a = play_match([build_agent(name) for _ in range(players)], seed=5)[1]
    b = play_match([build_agent(name) for _ in range(players)], seed=5)[1]
    assert a.digest() == b.digest()
    assert a.names == [name] * players
    a.replay()


def test_specs_are_picklable_recipes() -> None:
    spec = pickle.loads(pickle.dumps(AGENTS['grid']))
    agent = spec.build()
    assert isinstance(agent, GreedyAgent) and agent.name == 'grid' and agent.area_weights['blue'] == 2.0
    custom = AgentSpec.of('mine', HeuristicAgent, description='x', reroll_samples=2)
    assert custom.build().reroll_samples == 2  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match='unknown agent'):
        build_agent('genius')


def test_specs_with_requirements_import_their_class_when_built() -> None:
    lazy = AgentSpec.of('lazy', 'clever.agents.baselines:GreedyAgent', fox_weight=2.0)
    assert lazy.available and pickle.loads(pickle.dumps(lazy)).build().fox_weight == 2.0  # type: ignore[attr-defined]
    missing = AgentSpec.of('missing', 'no_such_module:Agent', requires=('no_such_module',))
    assert not missing.available
    with pytest.raises(ImportError):
        missing.build()
    spec = resolve_agent('neural:some/dir/net.pt')
    assert spec.name == 'neural:net' and spec.requires == ('torch',)
    assert Path(dict(spec.kwargs)['checkpoint']).parts[-3:] == ('some', 'dir', 'net.pt')
    assert resolve_agent('neural-search:x.pt').name == 'neural-search:x'
    assert resolve_agent('heuristic') is AGENTS['heuristic']


# ---------------------------------------------------------------------- the clock


@pytest.mark.parametrize('players', [1, 2, 4])
def test_the_clock_runs_down(players: int) -> None:
    per_round = 4 if players == 1 else players + 2
    rounds = SHEET.rounds_for(players)
    previous = None
    for obs in observations(players, seed=3):
        if obs.seat != 0:
            continue
        clock = Clock.of(obs)
        assert clock.total_picks == rounds * per_round
        assert 0 <= clock.picks_left < clock.total_picks and 0 <= clock.remaining < 1
        if previous is not None:
            assert clock.picks_left <= previous.picks_left
        previous = clock
    # The seat's last decision is in the last round; forced picks after it are taken without asking.
    assert previous is not None and previous.picks_left < per_round


def test_clock_at_the_first_solo_pick() -> None:
    first = next(o for o in observations(1, seed=1) if o.decision is DecisionKind.ACTIVE_PICK)
    clock = Clock.of(first)
    # the solo passive pick of round 1, then 5 rounds of 4 (the turn's later rolls are the dice economy's)
    assert (clock.picks_left, clock.rolls_left, clock.parts_left) == (1 + 5 * 4, 3 + 5 * 3, 1 + 5 * 2)
    assert round_parts(1) == [('gifts', 0), ('active', 0), ('solo_passive', 0)]


# ---------------------------------------------------------------------- the value function


@pytest.mark.parametrize('players', [1, 2])
def test_value_at_the_end_is_the_score(players: int) -> None:
    game, _ = play_match([build_agent('heuristic') for _ in range(players)], seed=2)
    evaluator = Evaluator(SHEET)
    end = Clock(0, 24, 0, 0)
    for player, score in zip(game.players, game.scores(), strict=True):
        assert evaluator.value(player, end) == pytest.approx(score.total)


def test_value_sees_more_than_the_points() -> None:
    evaluator = Evaluator(SHEET)
    obs = next(o for o in observations(1, seed=1) if o.decision is DecisionKind.ACTIVE_PICK)
    start = Clock.of(obs)
    sheet = own_sheet(obs)
    projected = evaluator.area_values(sheet, start)
    assert all(value > sheet.score(evaluator.areas).areas[a] for a, value in projected.items())
    blue = evaluator.areas['blue']
    marked = sheet.copy()
    marked.enter(blue, 4, None)
    assert evaluator.value(marked, start) > evaluator.value(sheet, start)


def test_placement_value() -> None:
    gift = parse_bonus(['X:yellow|blue|green', '6:orange|purple'])
    assert placement_value(gift, 'blue') is None
    assert placement_value(gift, 'purple') == 6
    assert placement_value(parse_bonus('4:orange'), 'orange') == 4


# ---------------------------------------------------------------------- the agents


def test_greedy_takes_the_most_points_now() -> None:
    obs = next(o for o in observations(1, seed=4) if o.decision is DecisionKind.ACTIVE_PICK)
    greedy = GreedyAgent()
    rated = greedy.rate(obs)
    choice = greedy.decide(obs)
    assert max(v for v, _ in rated) == next(v for v, a in rated if a == choice)
    assert all(v == float('-inf') for v, a in rated if a.kind is ActionKind.REROLL)


def test_heuristic_beats_greedy_on_the_same_dice() -> None:
    result = run_solo(['heuristic', 'greedy'], games=20, seed=11)
    diffs = [h - g for h, g in zip(result.stats['heuristic'].scores, result.stats['greedy'].scores, strict=True)]
    assert statistics.fmean(diffs) > 20


def test_lookahead_searches_with_forks() -> None:
    seen = observations(1, seed=6, agent='lookahead')
    picks = [o for o in seen if o.decision is DecisionKind.ACTIVE_PICK]
    assert picks and all(o.position is not None for o in picks)
    assert all(o.position is None for o in observations(1, seed=6, agent='heuristic'))


def test_observations_tell_the_bonus_and_the_part() -> None:
    seen = observations(2, seed=8, agent='heuristic')
    bonuses = [o for o in seen if o.decision is DecisionKind.BONUS]
    assert bonuses and all(o.bonus is not None for o in bonuses)
    assert all(o.bonus is None for o in seen if o.decision is not DecisionKind.BONUS)
    assert {o.part for o in seen} >= {'active', 'passive'}


# ---------------------------------------------------------------------- the benchmark


def test_intervals() -> None:
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and wilson_interval(0, 0) == (0.0, 1.0)
    assert mean_interval([1.0, 3.0]) == (2.0, pytest.approx(1.96 * 2**0.5 / 2**0.5))


def test_table_bench_rotates_seats() -> None:
    result = run_bench(['greedy', 'random', 'fox'], games=6, seed=1)
    assert all(s.games == 6 for s in result.stats.values())
    assert sum(s.wins for s in result.stats.values()) == pytest.approx(6)
    assert 'win%' in result.table() and 'greedy' in result.table()
    with pytest.raises(ValueError, match='2 to 4'):
        run_bench(['greedy'], games=1)


def test_solo_bench_pairs_the_dice() -> None:
    result = run_solo(['greedy', 'fox'], games=4, seed=2)
    assert result.players == 1 and all(s.games == 4 for s in result.stats.values())
    assert 'vs greedy' in result.table()
    with pytest.raises(ValueError, match='once'):
        run_solo(['greedy', 'greedy'], games=1)


def test_processes_do_not_change_the_result() -> None:
    one = run_bench(['greedy', 'random'], games=4, seed=3)
    two = run_bench(['greedy', 'random'], games=4, seed=3, processes=2)
    assert {n: s.scores for n, s in one.stats.items()} == {n: s.scores for n, s in two.stats.items()}
