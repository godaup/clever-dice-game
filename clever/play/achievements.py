"""Achievements: feats a player earns, derived from the saved games.

Most achievements are *feats*: a predicate over one finished saved game
(:meth:`~clever.play.session.HumanSession.saved`) that reads only its ``result`` facts (totals, ranks,
points per area, foxes, fields filled, actions earned and used) and the players. *Career*
achievements look at all finished games in order (and the rating after each rated one) and report progress
towards a goal, e.g. beating every agent at least once.

Nothing is stored separately: :func:`achievements` checks every finished game, so a newly added
achievement also counts the games played before it existed. Games in which the player took hints
from the coach do not count, nor games on another sheet than :data:`SHEET` (the thresholds and the
areas are that sheet's). Each achievement has a tier worth points (:data:`POINTS`), so collecting
them is a score too. To add one, append it to :data:`ACHIEVEMENTS` and translate its name and
description (``clever/i18n/de.json``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

Game = dict[str, Any]
Progress = tuple[int, int, int | None]  # (progress, goal, index of the game that reached the goal or None)

TIERS = ('bronze', 'silver', 'gold', 'legendary')
POINTS = {'bronze': 10, 'silver': 25, 'gold': 50, 'legendary': 100}
GROUPS = ('solo', 'table', 'sheet', 'career')
SHEET = 'ganz_schoen_clever'  # the sheet the achievements are made for
NETWORKS = ('neural', 'neural-search')
OPPONENTS = ('random', 'greedy', 'grid', 'track', 'fox', 'heuristic', 'lookahead', 'neural', 'neural-search')


@dataclass(frozen=True)
class Achievement:
    """A feat (``check(game, seat)``) or a career goal (``career(games, ratings)``)."""

    id: str
    name: str
    description: str
    icon: str
    tier: str
    group: str
    check: Callable[[Game, int], bool] | None = None
    career: Callable[[Sequence[Game], Sequence[float | None]], Progress] | None = None


# -- facts ---------------------------------------------------------------------------------------
def counts(game: Game) -> bool:
    """Whether a saved game counts for achievements: finished, on :data:`SHEET`, and played without hints."""
    on_sheet = (game.get('config') or {}).get('sheet', SHEET) == SHEET
    return bool(game.get('finished') and game.get('result') and not game.get('hints') and on_sheet)


def _r(game: Game, key: str, seat: int) -> Any:
    return game['result'][key][seat]


def _solo(game: Game) -> bool:
    return len(game['players']) == 1


def _total(game: Game, seat: int) -> int:
    return int(_r(game, 'totals', seat))


def _won(game: Game, seat: int) -> bool:
    return not _solo(game) and _r(game, 'ranks', seat) == 1


def _margin(game: Game, seat: int) -> int:
    """Points ahead of the best opponent (negative when behind)."""
    totals = game['result']['totals']
    return int(totals[seat] - max(t for i, t in enumerate(totals) if i != seat))


def _above(game: Game, seat: int) -> list[str]:
    """The agents the human finished above."""
    ranks = game['result']['ranks']
    return [p['agent'] for i, p in enumerate(game['players']) if i != seat and ranks[seat] < ranks[i]]


def _full(game: Game, seat: int, area: str) -> bool:
    size = game['result']['sizes'].get(area)
    return size is not None and _r(game, 'filled', seat).get(area) == size


def _left(game: Game, seat: int, action: str) -> int:
    return int(_r(game, 'earned', seat).get(action, 0) - _r(game, 'used', seat).get(action, 0))


# -- feats ---------------------------------------------------------------------------------------
def _solo_at_least(points: int) -> Callable[[Game, int], bool]:
    return lambda g, s: _solo(g) and _total(g, s) >= points


def _beats(*agents: str) -> Callable[[Game, int], bool]:
    return lambda g, s: any(agent in agents for agent in _above(g, s))


def _full_area(area: str) -> Callable[[Game, int], bool]:
    return lambda g, s: _full(g, s, area)


def _steady(g: Game, s: int) -> bool:
    return _solo(g) and _total(g, s) >= 220 and _r(g, 'used', s).get('reroll', 0) == 0


def _no_waste(g: Game, s: int) -> bool:
    earned = _r(g, 'earned', s)
    return all(earned.get(a, 0) >= 3 and _left(g, s, a) == 0 for a in ('reroll', 'extra_die'))


def _all_rounder(g: Game, s: int) -> bool:
    return min(_r(g, 'areas', s).values()) >= 20


# -- career --------------------------------------------------------------------------------------
Career = Callable[[Sequence[Game], Sequence[float | None]], Progress]


def _games_played(goal: int) -> Career:
    def career(games: Sequence[Game], ratings: Sequence[float | None]) -> Progress:
        return min(len(games), goal), goal, goal - 1 if len(games) >= goal else None

    return career


def _rating(goal: int) -> Career:
    def career(games: Sequence[Game], ratings: Sequence[float | None]) -> Progress:
        reached = next((i for i, r in enumerate(ratings) if r is not None and r >= goal), None)
        best = max((r for r in ratings if r is not None), default=0.0)
        return int(min(best, goal)), goal, reached

    return career


def _seen_them_all(games: Sequence[Game], ratings: Sequence[float | None]) -> Progress:
    beaten: set[str] = set()
    for i, game in enumerate(games):
        beaten |= {agent for agent in _above(game, int(game['human'])) if agent in OPPONENTS}
        if len(beaten) == len(OPPONENTS):
            return len(OPPONENTS), len(OPPONENTS), i
    return len(beaten), len(OPPONENTS), None


def _consistent(games: Sequence[Game], ratings: Sequence[float | None]) -> Progress:
    streak = best = 0
    for i, game in enumerate(games):
        if not _solo(game):
            continue
        streak = streak + 1 if _total(game, 0) >= 220 else 0
        best = max(best, streak)
        if streak >= 5:
            return 5, 5, i
    return best, 5, None


ACHIEVEMENTS: tuple[Achievement, ...] = (
    Achievement('solo-first', 'First roll', 'Finish a solo game.', '🎲', 'bronze', 'solo', lambda g, s: _solo(g)),
    Achievement('solo-200', 'Strong', 'Score 200 or more in a solo game.', '💪', 'bronze', 'solo', _solo_at_least(200)),
    Achievement(
        'solo-240', 'Excellent', 'Score 240 or more in a solo game.', '⭐', 'silver', 'solo', _solo_at_least(240)
    ),
    Achievement(
        'solo-260', 'Outstanding', 'Score 260 or more in a solo game.', '🌟', 'gold', 'solo', _solo_at_least(260)
    ),
    Achievement(
        'solo-281', 'Brilliant', 'Score more than 280 in a solo game.', '💎', 'gold', 'solo', _solo_at_least(281)
    ),
    Achievement(
        'solo-300', 'So clever', 'Score 300 or more in a solo game.', '👑', 'legendary', 'solo', _solo_at_least(300)
    ),
    Achievement(
        'solo-steady', 'Steady hand', 'Score 220 or more solo without a reroll.', '✋', 'silver', 'solo', _steady
    ),
    Achievement('table-win', 'First win', 'Win a game against agents.', '🏆', 'bronze', 'table', _won),
    Achievement(
        'table-full',
        'Full table',
        'Win a four-player game.',
        '🎉',
        'silver',
        'table',
        lambda g, s: _won(g, s) and len(g['players']) == 4,
    ),
    Achievement(
        'beat-lookahead', 'Looking further', 'Finish above lookahead.', '🔭', 'silver', 'table', _beats('lookahead')
    ),
    Achievement(
        'beat-network',
        'Beat the machine',
        'Finish above the trained network.',
        '🤖',
        'gold',
        'table',
        _beats(*NETWORKS),
    ),
    Achievement(
        'beat-search',
        'Deep thought',
        'Finish above neural-search.',
        '🧠',
        'legendary',
        'table',
        _beats('neural-search'),
    ),
    Achievement(
        'photo-finish',
        'Photo finish',
        'Win by 2 points or fewer.',
        '📸',
        'silver',
        'table',
        lambda g, s: _won(g, s) and _margin(g, s) <= 2,
    ),
    Achievement(
        'landslide',
        'Landslide',
        'Win by 60 points or more.',
        '⛰️',
        'silver',
        'table',
        lambda g, s: _won(g, s) and _margin(g, s) >= 60,
    ),
    Achievement(
        'five-foxes',
        'Fox den',
        'Collect all five foxes in one game.',
        '🦊',
        'gold',
        'sheet',
        lambda g, s: _r(g, 'foxes', s) >= 5,
    ),
    Achievement(
        'fox-points',
        'Sly',
        'Foxes worth 80 points or more.',
        '🐾',
        'silver',
        'sheet',
        lambda g, s: _r(g, 'foxes', s) * _r(g, 'fox_value', s) >= 80,
    ),
    Achievement('full-yellow', 'Sunshine', 'Fill the whole yellow area.', '🟨', 'gold', 'sheet', _full_area('yellow')),
    Achievement('full-blue', 'Deep blue', 'Fill the whole blue area.', '🟦', 'bronze', 'sheet', _full_area('blue')),
    Achievement('full-green', 'Evergreen', 'Fill the whole green track.', '🟩', 'silver', 'sheet', _full_area('green')),
    Achievement('full-orange', 'Glow', 'Fill the whole orange track.', '🟧', 'silver', 'sheet', _full_area('orange')),
    Achievement('full-purple', 'Royal', 'Fill the whole purple track.', '🟪', 'silver', 'sheet', _full_area('purple')),
    Achievement(
        'all-rounder', 'All-rounder', 'Score at least 20 points in every area.', '🎯', 'silver', 'sheet', _all_rounder
    ),
    Achievement(
        'no-waste',
        'Nothing wasted',
        'Earn and use at least 3 rerolls and 3 extra dice, none left over.',
        '♻️',
        'bronze',
        'sheet',
        _no_waste,
    ),
    Achievement('games-10', 'Regular', 'Finish 10 games.', '📅', 'bronze', 'career', career=_games_played(10)),
    Achievement('games-50', 'Devoted', 'Finish 50 games.', '📚', 'silver', 'career', career=_games_played(50)),
    Achievement(
        'consistent',
        'Consistent',
        'Score 220 or more in five solo games in a row.',
        '📈',
        'gold',
        'career',
        career=_consistent,
    ),
    Achievement(
        'seen-them-all',
        'Seen them all',
        'Finish above every agent at least once.',
        '🗺️',
        'gold',
        'career',
        career=_seen_them_all,
    ),
    Achievement(
        'rating-1800', 'Rising', 'Reach an Elo rating of 1800.', '🥉', 'silver', 'career', career=_rating(1800)
    ),
    Achievement('rating-2200', 'Expert', 'Reach an Elo rating of 2200.', '🥈', 'gold', 'career', career=_rating(2200)),
    Achievement(
        'rating-2500', 'Master', 'Reach an Elo rating of 2500.', '🥇', 'legendary', 'career', career=_rating(2500)
    ),
)
BY_ID = {a.id: a for a in ACHIEVEMENTS}


def earned(game: Game) -> list[str]:
    """The feats of a saved game (none if the game does not count)."""
    if not counts(game):
        return []
    seat = int(game['human'])
    return [a.id for a in ACHIEVEMENTS if a.check is not None and a.check(game, seat)]


def achievements(games: Sequence[Game], ratings: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Every achievement with its state over ``games`` (saved games in the order they were played).

    ``ratings`` maps a game id to the human's rating after it (rated games only). Each entry has the
    achievement's fields, ``earned`` (the id and time of the first game that earned it, or ``None``),
    ``count`` (how many games earned a feat) and, for career goals, ``progress`` and ``goal``.
    """
    played = [g for g in games if counts(g)]
    history = [(ratings or {}).get(g['id']) for g in played]
    out = []
    for a in ACHIEVEMENTS:
        entry: dict[str, Any] = {
            'id': a.id,
            'name': a.name,
            'description': a.description,
            'icon': a.icon,
            'tier': a.tier,
            'points': POINTS[a.tier],
            'group': a.group,
            'earned': None,
        }
        if a.check is not None:
            hits = [g for g in played if a.check(g, int(g['human']))]
            entry['count'] = len(hits)
            if hits:
                entry['earned'] = {'game': hits[0]['id'], 'at': hits[0].get('finished_at')}
        else:
            assert a.career is not None
            progress, goal, index = a.career(played, history)
            entry.update(progress=progress, goal=goal)
            if index is not None:
                entry['earned'] = {'game': played[index]['id'], 'at': played[index].get('finished_at')}
        out.append(entry)
    return out


def score(entries: Sequence[dict[str, Any]]) -> int:
    """The achievement points of :func:`achievements` entries."""
    return sum(e['points'] for e in entries if e['earned'])


__all__ = ['ACHIEVEMENTS', 'Achievement', 'BY_ID', 'GROUPS', 'POINTS', 'TIERS', 'achievements', 'earned', 'score']
