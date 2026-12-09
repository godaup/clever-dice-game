"""A value function for a player's sheet: its projected final score.

:class:`Evaluator` estimates what a sheet will be worth at the end of the game: the points it has, plus
what the player's remaining dice picks are expected to add. The picks still to come
(:class:`Clock`, from the turn structure) and the bonus entries they bring are spread evenly over
the areas that still have room; then

* a **grid** is worth its points plus, for every unfinished line, the line's points and bonus times
  the chance that all its free fields get filled; count points are read off at the expected final
  number of marks (so a mark is worth the slope there, not the next step up);
* a **track** is worth its points plus the expected entries of the fields it will still reach
  (harder minimums cost more picks), their bonuses, and for ``last`` scoring the points of the
  expected last field; an increasing track loses value while its last number blocks the next;
* **foxes** are worth the weakest area's projected value each, and unused rerolls and extra dice
  are worth something only while there are turns left to use them.

The value of a move is the value after it minus the value before. Every constant is a field of
:class:`Weights`, so agents can be tuned (and later fitted) without touching the code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from clever.areas import EMPTY, Area, GridArea, TrackArea
from clever.engine import ACTIVE, GIFTS, PASSIVE, SOLO_PASSIVE, DecisionKind, Observation, PlayerState, compile_sheet
from clever.engine.game import EXTRA_DIE_ACTION, REROLL_ACTION, ROLLS_PER_TURN
from clever.sheets import ACTION, CHOICE, FOX, MARK, Bonus, Sheet


@dataclass(frozen=True)
class Weights:
    """The constants of the value function (and of the agents' dice economy).

    The defaults come from a coordinate search on paired solo games (December 2026) and were checked on
    the benchmark's seeds, which the search did not use.
    """

    bonus_rate: float = 0.3  # bonus entries per dice pick
    fill_cap: float = 0.95  # the highest chance that a free grid field gets filled
    sum_mean: float = 2.52  # the expected number of an entry on a sum track (before multipliers)
    increasing_mean: float = 3.6  # ... on an increasing sum track
    increasing_cost: float = 1.3  # picks per field on an increasing track
    increasing_block: float = 4.0  # the cost of a last number that blocks the next (scaled by the block table)
    minimum_softness: float = 0.3  # picks per field = (1 / P(die >= minimum)) ** softness
    mark: float = 5.0  # an X bonus (in line and field potentials)
    number: float = 1.0  # a number bonus: value x this
    fox_potential: float = 10.0  # a fox still to earn (in line and field potentials)
    reroll: float = 2.0  # an unused reroll while there are rolls left
    reroll_use: float = 0.6  # rerolls usable per own roll still to come
    extra_die: float = 4.5  # an unused extra die while there are turn parts left
    extra_die_use: float = 1.0  # extra dice usable per own turn part still to come
    economy: float = 12.5  # the value of a further pick in the current active turn
    economy_decay: float = 0.55  # chance that one die of the pool offers nothing good


# How much a last number on an increasing track blocks the next (1-6; 6 resets, an X blocks nothing).
BLOCK = {1: 0.0, 2: 0.08, 3: 0.2, 4: 0.4, 5: 0.7, 6: 0.0}


@dataclass(frozen=True)
class Clock:
    """Where the game stands for one seat, counted in its own dice picks."""

    picks_left: int  # own dice picks to come after the current decision (not the current turn's later rolls)
    total_picks: int  # own dice picks in a whole game
    rolls_left: int  # own active rolls still to come, the current one included (for rerolls)
    parts_left: int  # own turn parts after the current one (where extra dice can be used)

    @property
    def remaining(self) -> float:
        """The share of the game still to come, 1 at the start and 0 at the end."""
        return self.picks_left / self.total_picks

    @staticmethod
    def of(obs: Observation) -> Clock:
        """Count the seat's picks, rolls and turn parts to come: in this round's later parts and after."""
        seat = obs.seat
        parts = round_parts(obs.players)
        active = obs.active if obs.part in (ACTIVE, PASSIVE) and obs.active is not None else 0
        current = parts.index((obs.part, active))
        picks = rolls = after = 0
        for part, active in parts[current + 1 :]:
            p, r, a = _own_share(part, active, seat)
            picks, rolls, after = picks + p, rolls + r, after + a
        per_round = [_own_share(part, active, seat) for part, active in parts]
        rounds_after = obs.rounds - obs.round
        picks += rounds_after * sum(p for p, _, _ in per_round)
        rolls += rounds_after * sum(r for _, r, _ in per_round)
        after += rounds_after * sum(a for _, _, a in per_round)
        rolling = obs.decision in (DecisionKind.ACTIVE_PICK, DecisionKind.BONUS) and obs.roll > 0
        if obs.part == ACTIVE and active == seat and rolling:
            # The turn's later rolls are left out of the picks: whether they come depends on the dice the
            # current pick leaves, which the agents value themselves (the dice economy).
            rolls += ROLLS_PER_TURN - obs.roll + 1
        total = obs.rounds * sum(p for p, _, _ in per_round)
        return Clock(picks, total, rolls, after)


def round_parts(players: int) -> list[tuple[str, int]]:
    """A round's parts in order, as ``(part, active seat)`` (see ``Game.turns``)."""
    if players == 1:
        return [(GIFTS, 0), (ACTIVE, 0), (SOLO_PASSIVE, 0)]
    return [(GIFTS, 0)] + [(part, seat) for seat in range(players) for part in (ACTIVE, PASSIVE)]


def _own_share(part: str, active: int, seat: int) -> tuple[int, int, int]:
    """A seat's picks, rolls and turn parts in one part of a round."""
    if part == ACTIVE:
        return (ROLLS_PER_TURN, ROLLS_PER_TURN, 1) if active == seat else (0, 0, 0)
    if part in (PASSIVE, SOLO_PASSIVE):
        return (1, 0, 1) if part == SOLO_PASSIVE or active != seat else (0, 0, 0)
    return (0, 0, 0)


def own_sheet(obs: Observation) -> PlayerState:
    """The observer's sheet as a :class:`PlayerState` to try moves on."""
    view = obs.own
    player = PlayerState(compile_sheet(obs.sheet).areas, dict(obs.sheet.actions))
    player.restore(
        (tuple(view.areas.values()), view.foxes, tuple(view.actions_earned.values()), tuple(view.actions_used.values()))
    )
    return player


def interpolate(points: Sequence[int], x: float) -> float:
    """``points[x]`` for a fractional index (clamped to the table)."""
    if x <= 0:
        return float(points[0])
    top = len(points) - 1
    if x >= top:
        return float(points[top])
    low = int(x)
    return points[low] + (points[low + 1] - points[low]) * (x - low)


class _Grid:
    def __init__(self, area: GridArea) -> None:
        self.area = area
        self.lines = tuple((line.fields, line.points, line.bonus) for line in area.lines)
        self.count_points = area.count_points


class _Track:
    def __init__(self, area: TrackArea, w: Weights) -> None:
        self.area = area
        if area.increasing:
            costs = [w.increasing_cost] * area.size
            means = [w.increasing_mean] * area.size
        else:
            costs = [(6 / (7 - min(6, m))) ** w.minimum_softness for m in area.minimums]
            means = [w.sum_mean * mult for mult in area.multipliers]
        self.costs = costs
        self.means = means if area.scoring == 'sum' else [0.0] * area.size
        self.last_points = [0, *area.points] if area.scoring == 'last' else None


class _Tables:
    """What depends only on the clock: line and field bonus values, and the area values seen so far."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.lines: dict[str, list[tuple[tuple[int, ...], float]]] = {}  # per grid: (fields, points + bonus)
        self.fields: dict[str, list[float]] = {}  # per track: mean + bonus value per field
        self.areas: dict[tuple[str, tuple[int, ...], float], float] = {}  # (area, state, budget) -> value


class Evaluator:
    """The projected final score of a sheet (see the module docstring).

    Within one clock (one decision), bonus values are computed once and every area's value is cached
    by its state and budget, so trying a move re-projects only the areas it changes.
    """

    def __init__(self, sheet: Sheet, weights: Weights | None = None) -> None:
        self.sheet = sheet
        self.w = weights if weights is not None else Weights()
        self.areas: dict[str, Area] = compile_sheet(sheet).areas
        self.models: dict[str, _Grid | _Track | None] = {}
        for area_id, area in self.areas.items():
            if isinstance(area, GridArea):
                self.models[area_id] = _Grid(area)
            elif isinstance(area, TrackArea):
                self.models[area_id] = _Track(area, self.w)
            else:  # an unknown kind: valued by its points only
                self.models[area_id] = None
        self._tables: _Tables | None = None

    def tables(self, clock: Clock) -> _Tables:
        """Bonus values and the area cache for a clock, rebuilt when the clock changes."""
        tables = self._tables
        if tables is not None and (tables.clock is clock or tables.clock == clock):
            return tables
        tables = _Tables(clock)
        for area_id, model in self.models.items():
            if isinstance(model, _Grid):
                tables.lines[area_id] = [
                    (fields, points + self.bonus_value(bonus, clock)) for fields, points, bonus in model.lines
                ]
            elif isinstance(model, _Track):
                bonuses = model.area.bonuses
                tables.fields[area_id] = [
                    model.means[f] + self.bonus_value(bonuses[f], clock) for f in range(model.area.size)
                ]
        self._tables = tables
        return tables

    # ------------------------------------------------------------------ bonuses and actions

    def action_value(self, action: str, clock: Clock) -> float:
        """The value of one more unused action of a kind."""
        if action == REROLL_ACTION:
            return self.w.reroll if clock.rolls_left > 0 else 0.0
        if action == EXTRA_DIE_ACTION:
            return self.w.extra_die if clock.parts_left > 0 else 0.0
        return 0.0

    def bonus_value(self, bonus: Bonus | None, clock: Clock) -> float:
        """A rough value of a bonus still to earn (for potentials)."""
        if bonus is None:
            return 0.0
        if bonus.kind == FOX:
            return self.w.fox_potential * clock.remaining
        if bonus.kind == ACTION:
            return self.action_value(str(bonus.action), clock)
        if bonus.kind == MARK:
            return self.w.mark
        if bonus.kind == CHOICE:
            return max(self.bonus_value(option, clock) for option in bonus.options)
        return self.w.number * (bonus.value or 0)

    def resources(self, player: PlayerState, clock: Clock) -> float:
        w = self.w
        value = 0.0
        rerolls = player.available(REROLL_ACTION) if REROLL_ACTION in player.earned else 0
        if rerolls and clock.rolls_left:
            value += w.reroll * min(rerolls, w.reroll_use * clock.rolls_left)
        extra = player.available(EXTRA_DIE_ACTION) if EXTRA_DIE_ACTION in player.earned else 0
        if extra and clock.parts_left:
            value += w.extra_die * min(extra, w.extra_die_use * clock.parts_left)
        return value

    # ------------------------------------------------------------------ the sheet

    def area_values(self, player: PlayerState, clock: Clock) -> dict[str, float]:
        """The projected final value of every area."""
        w = self.w
        states = player.areas
        free = {area_id: state.count(EMPTY) for area_id, state in states.items()}
        entries = clock.picks_left * (1 + w.bonus_rate)
        budgets = self._budgets(free, entries)
        tables = self.tables(clock)
        cache = tables.areas
        values: dict[str, float] = {}
        for area_id, model in self.models.items():
            state = states[area_id]
            key = (area_id, tuple(state), budgets[area_id])
            value = cache.get(key)
            if value is None:
                if model is None or not free[area_id]:
                    value = float(self.areas[area_id].score(state))
                elif isinstance(model, _Grid):
                    value = self._grid(model, state, free[area_id], budgets[area_id], tables.lines[area_id])
                else:
                    value = self._track(model, state, budgets[area_id], tables.fields[area_id])
                cache[key] = value
            values[area_id] = value
        return values

    def value(self, player: PlayerState, clock: Clock) -> float:
        """The projected final score of the sheet."""
        values = self.area_values(player, clock)
        return sum(values.values()) + player.foxes * min(values.values()) + self.resources(player, clock)

    @staticmethod
    def _budgets(free: dict[str, int], entries: float) -> dict[str, float]:
        """Spread the expected entries evenly over the areas with room (no area gets more than its room)."""
        budgets = {area_id: 0.0 for area_id in free}
        open_areas = [area_id for area_id, room in free.items() if room]
        while open_areas and entries > 1e-9:
            share = entries / len(open_areas)
            still_open = []
            for area_id in open_areas:
                room = free[area_id] - budgets[area_id]
                take = min(share, room)
                budgets[area_id] += take
                entries -= take
                if room - take > 1e-9:
                    still_open.append(area_id)
            if len(still_open) == len(open_areas):
                break
            open_areas = still_open
        return budgets

    def _grid(
        self, model: _Grid, state: list[int], free: int, budget: float, lines: list[tuple[tuple[int, ...], float]]
    ) -> float:
        area = model.area
        value = float(area.score(state))
        fill = min(self.w.fill_cap, budget / free)
        if model.count_points is not None:
            marked = len(state) - free
            value += interpolate(model.count_points, marked + fill * free) - model.count_points[marked]
        for fields, line_value in lines:
            open_fields = 0
            for f in fields:
                if state[f] == EMPTY:
                    open_fields += 1
            if open_fields:
                value += line_value * fill**open_fields
        return value

    def _track(self, model: _Track, state: list[int], budget: float, fields: list[float]) -> float:
        area = model.area
        value = float(area.score(state))
        start = area.next_field(state)
        reached = float(start)
        left = budget
        for f in range(start, area.size):
            cost = model.costs[f]
            reach = 1.0 if left >= cost else left / cost
            if reach <= 0:
                break
            left -= cost
            reached += reach
            value += reach * fields[f]
        if model.last_points is not None:
            value += interpolate(model.last_points, reached) - model.last_points[start]
        if area.increasing and start and start < area.size and budget > 0:
            last = state[start - 1]
            if last != area.reset_after:  # a high last number blocks the entries still to come
                value -= self.w.increasing_block * BLOCK.get(last, 0.0) * min(1.0, budget)
        return value
