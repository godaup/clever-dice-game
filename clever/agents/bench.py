"""Benchmark agents over many seeded games: at the table, and solo.

* **At the table** (:func:`run_bench`, 2-4 seats): each dice seed is played once per rotation of the
  lineup (``players`` games), so every agent meets the same dice from every seat (common random
  numbers). Per agent: the win rate with a 95% Wilson interval (shared wins count fractionally),
  the mean score and rank, and the mean points per area.
* **Solo** (:func:`run_solo`): every agent plays the same seeds alone; per agent the mean score
  with a 95% interval, its spread, the points per area, and the paired difference to the first
  agent (the same dice make this far tighter than comparing two means).

Each game's randomness derives only from ``(seed, game index)``, so a benchmark is reproducible
and gives identical results with any number of processes.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from clever._mp import get_context, init_worker
from clever.agents.match import play_match
from clever.agents.registry import AGENTS, AgentSpec
from clever.sheets import load_sheet

T = TypeVar('T')
R = TypeVar('R')

Seat = str | AgentSpec


def wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a rate (well-behaved near 0 and 1)."""
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_interval(values: Sequence[float], z: float = 1.96) -> tuple[float, float]:
    """The mean and the half-width of its normal 95% interval."""
    if not values:
        return (0.0, 0.0)
    mean = statistics.fmean(values)
    if len(values) < 2:
        return (mean, math.inf)
    return (mean, z * statistics.stdev(values) / math.sqrt(len(values)))


@dataclass
class AgentStats:
    """One agent's results, pooled over every seat it took."""

    name: str
    scores: list[int] = field(default_factory=list)  # per game, in game order
    wins: float = 0.0
    rank_total: int = 0
    areas: dict[str, int] = field(default_factory=dict)  # summed points per area, foxes included

    @property
    def games(self) -> int:
        return len(self.scores)

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def mean_rank(self) -> float:
        return self.rank_total / self.games if self.games else 0.0

    def mean_area(self, area: str) -> float:
        return self.areas.get(area, 0) / self.games if self.games else 0.0


@dataclass
class BenchResult:
    players: int  # 1: solo
    games: int  # per agent (solo) or in total (table)
    lineup: list[str]
    stats: dict[str, AgentStats]
    columns: list[str]  # the areas, then 'foxes'

    def table(self) -> str:
        """A fixed-width text report."""
        cols = ' '.join(f'{c[:6]:>6}' for c in self.columns)
        if self.players == 1:
            return self._solo_table(cols)
        lines = [
            f'{self.games} games, {self.players} players, lineup: {", ".join(self.lineup)}',
            f'{"agent":<12} {"seats":>5} {"win%":>6} {"95% CI":>13} {"score":>6} {"rank":>5}  {cols}',
        ]
        for s in sorted(self.stats.values(), key=lambda s: -s.win_rate):
            lo, hi = wilson_interval(s.wins, s.games)
            areas = ' '.join(f'{s.mean_area(c):6.1f}' for c in self.columns)
            lines.append(
                f'{s.name:<12} {s.games:>5} {100 * s.win_rate:6.1f} {100 * lo:5.1f}-{100 * hi:5.1f}%'
                f' {statistics.fmean(s.scores):6.1f} {s.mean_rank:5.2f}  {areas}'
            )
        return '\n'.join(lines)

    def _solo_table(self, cols: str) -> str:
        first = self.stats[self.lineup[0]]
        versus_header = 'vs ' + first.name[:9]
        lines = [
            f'{self.games} solo games per agent, the same dice for all',
            f'{"agent":<12} {"mean":>6} {"±95%":>5} {"sd":>5} {"min":>4} {"max":>4} {versus_header:>15}  {cols}',
        ]
        for name in self.lineup:
            s = self.stats[name]
            mean, half = mean_interval(s.scores)
            if s is first:
                versus = ''
            else:
                diff, diff_half = mean_interval([a - b for a, b in zip(s.scores, first.scores, strict=True)])
                versus = f'{diff:+.1f} ±{diff_half:.1f}'
            areas = ' '.join(f'{s.mean_area(c):6.1f}' for c in self.columns)
            sd = statistics.stdev(s.scores) if len(s.scores) > 1 else 0.0
            lines.append(
                f'{s.name:<12} {mean:6.1f} {half:5.1f} {sd:5.1f} {min(s.scores):4d} {max(s.scores):4d}'
                f' {versus:>15}  {areas}'
            )
        return '\n'.join(lines)


# One game: (index, dice seed, the seats' specs, sheet) -> per seat (name, total, rank, points per column).
Job = tuple[int, int, tuple[AgentSpec, ...], str]
Outcome = list[tuple[str, int, int, dict[str, int]]]


def _play(job: Job) -> Outcome:
    _index, seed, seats, sheet_id = job
    game, _ = play_match([spec.build() for spec in seats], seed=seed, sheet_id=sheet_id)
    scores = game.scores()
    ranks = game.ranks()
    outcome = []
    for spec, score, rank in zip(seats, scores, ranks, strict=True):
        points = dict(score.areas)
        points['foxes'] = score.fox_points
        outcome.append((spec.name, score.total, rank, points))
    return outcome


def _map(fn: Callable[[T], R], jobs: list[T], processes: int) -> list[R]:
    if processes > 1 and len(jobs) > 1:
        with get_context().Pool(processes, initializer=init_worker) as pool:
            return pool.map(fn, jobs, chunksize=max(1, len(jobs) // (processes * 8)))
    return [fn(job) for job in jobs]


def _specs(lineup: Sequence[Seat]) -> tuple[AgentSpec, ...]:
    specs = []
    for seat in lineup:
        if isinstance(seat, AgentSpec):
            specs.append(seat)
        elif seat in AGENTS:
            specs.append(AGENTS[seat])
        else:
            raise ValueError(f'unknown agent {seat!r}; known: {", ".join(AGENTS)}')
    return tuple(specs)


def _dice_seed(seed: int, index: int) -> int:
    return seed * 1_000_003 + index


def _columns(sheet_id: str) -> list[str]:
    return [area.id for area in load_sheet(sheet_id).areas] + ['foxes']


def run_bench(
    lineup: Sequence[Seat], games: int = 200, seed: int = 0, processes: int = 1, sheet_id: str = 'ganz_schoen_clever'
) -> BenchResult:
    """Play ``lineup`` (2-4 seats; registry names or specs) at one table ``games`` times.

    Game ``g`` uses dice seed ``g // players`` and rotates the lineup by ``g % players`` seats, so
    a multiple of the player count gives every agent every seat with the same dice.
    """
    specs = _specs(lineup)
    n = len(specs)
    if not 2 <= n <= 4:
        raise ValueError(f'a table has 2 to 4 seats, got {n} (use run_solo for one)')
    jobs: list[Job] = []
    for g in range(games):
        shift = g % n
        jobs.append((g, _dice_seed(seed, g // n), specs[shift:] + specs[:shift], sheet_id))
    stats = {spec.name: AgentStats(spec.name) for spec in specs}
    for outcome in _map(_play, jobs, processes):
        winners = sum(1 for _, _, rank, _ in outcome if rank == 1)
        for name, total, rank, points in outcome:
            s = stats[name]
            s.scores.append(total)
            s.rank_total += rank
            if rank == 1:
                s.wins += 1 / winners
            for column, p in points.items():
                s.areas[column] = s.areas.get(column, 0) + p
    return BenchResult(n, games, [spec.name for spec in specs], stats, _columns(sheet_id))


def run_solo(
    agents: Sequence[Seat], games: int = 200, seed: int = 0, processes: int = 1, sheet_id: str = 'ganz_schoen_clever'
) -> BenchResult:
    """Every agent plays ``games`` solo games on the same dice seeds."""
    specs = _specs(agents)
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError('list each agent once')
    jobs: list[Job] = [(g, _dice_seed(seed, g), (spec,), sheet_id) for spec in specs for g in range(games)]
    stats = {spec.name: AgentStats(spec.name) for spec in specs}
    for outcome in _map(_play, jobs, processes):
        name, total, _rank, points = outcome[0]
        s = stats[name]
        s.scores.append(total)
        for column, p in points.items():
            s.areas[column] = s.areas.get(column, 0) + p
    return BenchResult(1, games, [spec.name for spec in specs], stats, _columns(sheet_id))
