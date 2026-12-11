"""Elo ratings: fixed ratings for the agents, and the human's rating derived from their games.

A table game of 2-4 players is scored as one pairwise result against every opponent: ranked above
(total, then the best single area) is a win, a shared rank a draw, with the usual Elo expectation
``1 / (1 + 10 ** ((opponent - player) / 400))``. The agents never change their rating:
:data:`AGENT_ELO` was fitted by maximum likelihood on the same pairwise model over thousands of
simulated games between random lineups of agents, so a human's rating is on the same scale.
:func:`player_history` replays the human's finished games in order and returns the rating after each.
Solo games have no opponent and are not rated (their score is the measure), and neither are games in
which the human took hints from the coach, nor games on another sheet than :data:`RATED_SHEET`.

Regenerate the table with ``python -m clever.play.rating`` (with PyTorch installed for the network).
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

# Fitted with calibrate(games=20000, seed=0): about 7,500 games per agent, standard errors ~10 points;
# ``random`` is anchored at 1000. ``neural-search`` is not in the simulation (it takes seconds per game):
# its rating adds its head-to-head result against ``neural`` (53.2% of 400 two-player games,
# docs/training.md) to the network's.
AGENT_ELO: dict[str, int] = {
    'neural-search': 2654,
    'neural': 2631,
    'lookahead': 2286,
    'heuristic': 2209,
    'track': 1382,
    'grid': 1354,
    'fox': 1322,
    'greedy': 1313,
    'random': 1000,
}

ANCHOR = ('random', 1000.0)
DEFAULT_AGENT_ELO = 1500  # agents without a fitted rating (networks from checkpoint files)
RATED_SHEET = 'ganz_schoen_clever'  # the sheet the ratings were fitted on; games on others are not rated
START = 1500  # a new player's rating
K_PROVISIONAL, K = 48.0, 24.0  # the rating change per game: larger for the first PROVISIONAL games
PROVISIONAL = 10
SEARCH_SHARE = 0.532  # neural-search against neural, two players


def agent_elo(agent: str) -> int:
    """The fixed rating of an agent (by registry name)."""
    return AGENT_ELO.get(agent, DEFAULT_AGENT_ELO)


def expected(rating: float, opponent: float) -> float:
    """The expected score (win = 1, draw = ½) against one opponent."""
    return 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))


def pairwise(ranks: Sequence[int], seat: int) -> list[tuple[int, float]]:
    """``(opponent seat, result)`` for ``seat``: 1 ranked above, ½ the same rank, 0 below (1 = first)."""
    return [
        (other, 1.0 if ranks[seat] < ranks[other] else 0.5 if ranks[seat] == ranks[other] else 0.0)
        for other in range(len(ranks))
        if other != seat
    ]


@dataclass(frozen=True)
class RatedGame:
    """One finished table game, as the rating needs it."""

    id: str
    ranks: tuple[int, ...]
    seat: int  # the human
    opponents: tuple[str, ...]  # the agent per seat ('' for the human)


@dataclass(frozen=True)
class RatingPoint:
    """The human's rating after one game."""

    id: str
    before: float
    after: float
    games: int  # rated games so far, this one included


def update(rating: float, game: RatedGame, games_played: int) -> float:
    """The rating after ``game``; the K-factor is shared between the opponents."""
    results = pairwise(game.ranks, game.seat)
    k = (K_PROVISIONAL if games_played < PROVISIONAL else K) / len(results)
    return rating + k * sum(score - expected(rating, agent_elo(game.opponents[o])) for o, score in results)


def rated_game(saved: dict[str, Any]) -> RatedGame | None:
    """A saved game (:meth:`~clever.play.session.HumanSession.saved`) as a rated game, if it counts.

    It counts when it is finished, has opponents, the human took no hints, and it was played on the
    rated sheet (the agents' ratings were fitted there).
    """
    result = saved.get('result')
    players = saved.get('players') or []
    if not saved.get('finished') or not result or len(players) < 2 or saved.get('hints'):
        return None
    if (saved.get('config') or {}).get('sheet', RATED_SHEET) != RATED_SHEET:
        return None
    agents = tuple('' if p['agent'] == 'human' else str(p['agent']) for p in players)
    return RatedGame(str(saved['id']), tuple(result['ranks']), int(saved['human']), agents)


def player_history(games: Iterable[RatedGame], start: float = START) -> list[RatingPoint]:
    """The human's rating after each game (``games`` in the order they were played)."""
    rating, out = start, []
    for n, game in enumerate(games):
        after = update(rating, game, n)
        out.append(RatingPoint(game.id, rating, after, n + 1))
        rating = after
    return out


# -- calibration -----------------------------------------------------------------------------------
POOL = ('random', 'greedy', 'grid', 'track', 'fox', 'heuristic', 'lookahead', 'neural')


def _game(job: tuple[int, int, tuple[str, ...]]) -> tuple[list[str], list[int]]:
    """One game between a random lineup: (agent per seat, rank per seat)."""
    from clever.agents import build_agent
    from clever.agents.match import play_match

    index, seed, pool = job
    rng = random.Random(seed * 1_000_003 + index)
    lineup = rng.sample(pool, rng.randint(2, 4))
    game, _ = play_match([build_agent(name) for name in lineup], seed=rng.getrandbits(31))
    return lineup, game.ranks()


def fit(results: Sequence[tuple[Sequence[str], Sequence[int]]], iterations: int = 500) -> dict[str, float]:
    """Maximum-likelihood Elo ratings (Bradley-Terry, draws as half wins), anchored at :data:`ANCHOR`."""
    wins: dict[str, float] = {}
    meetings: dict[tuple[str, str], int] = {}
    for lineup, ranks in results:
        for seat, name in enumerate(lineup):
            wins.setdefault(name, 0.0)
            for other, score in pairwise(ranks, seat):
                wins[name] += score
                pair = (name, lineup[other])
                meetings[pair] = meetings.get(pair, 0) + 1
    opponents: dict[str, list[tuple[str, int]]] = {name: [] for name in wins}
    for (a, b), n in meetings.items():
        opponents[a].append((b, n))
    for name in wins:  # a weak prior keeps an agent that never wins finite: a win and a loss against 1.0
        wins[name] += 1.0
        opponents[name].append(('', 2))
    strength = {name: 1.0 for name in wins}
    for _ in range(iterations):  # the minorization-maximization update (Hunter 2004)
        fixed = {**strength, '': 1.0}
        strength = {
            name: wins[name] / sum(n / (fixed[name] + fixed[b]) for b, n in opponents[name]) for name in strength
        }
    anchor, value = ANCHOR
    base = math.log10(strength[anchor]) if anchor in strength else 0.0
    return {name: value + 400.0 * (math.log10(s) - base) for name, s in strength.items()}


def calibrate(
    games: int = 20000, seed: int = 0, processes: int = 1, pool: Sequence[str] = POOL
) -> tuple[dict[str, float], dict[str, int]]:
    """Play ``games`` random-lineup games; the fitted ratings and each agent's number of games."""
    from clever._mp import get_context, init_worker

    jobs = [(g, seed, tuple(pool)) for g in range(games)]
    if processes > 1:
        with get_context().Pool(processes, initializer=init_worker) as workers:
            results = workers.map(_game, jobs, chunksize=max(1, games // (processes * 16)))
    else:
        results = [_game(job) for job in jobs]
    counts: dict[str, int] = {}
    for lineup, _ in results:
        for name in lineup:
            counts[name] = counts.get(name, 0) + 1
    return fit(results), counts


def search_elo(neural: float, share: float = SEARCH_SHARE) -> float:
    """``neural-search``'s rating from its two-player share against ``neural``."""
    return neural + 400.0 * math.log10(share / (1.0 - share))


def _main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - the regeneration script
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Fit the agents' Elo ratings by simulation.")
    parser.add_argument('--games', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--processes', type=int, default=10)
    args = parser.parse_args(argv)
    ratings, counts = calibrate(args.games, args.seed, args.processes)
    if 'neural' in ratings:
        ratings['neural-search'] = search_elo(ratings['neural'])
    for name, value in sorted(ratings.items(), key=lambda kv: -kv[1]):
        print(f'{name:14s} {value:7.1f}  ({counts.get(name, 0)} games)')
    print(json.dumps({k: round(v) for k, v in sorted(ratings.items(), key=lambda kv: -kv[1])}, indent=4))


if __name__ == '__main__':  # pragma: no cover
    _main()
