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

Later mechanics are projected the same way: a grid with two marks per field counts circles for its
lines and expected crosses for its table; a track's other orders, skipping, pair scoring, count
scoring, number effects and bonuses between fields adjust its field values; a **chain** spreads its
entries over both sides (``ends``: the points at the expected outermost fields); **regions** are
worth their table at the expected number of regions marked, plus their columns and bonuses by the
chance of completing them. Kinds without a model are worth their points.

The value of a move is the value after it minus the value before. Every constant is a field of
:class:`Weights`, so agents can be tuned (and later fitted) without touching the code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from clever.areas import CIRCLE, CROSS, EMPTY, Area, ChainArea, GridArea, RegionsArea, TrackArea
from clever.engine import ACTIVE, GIFTS, PASSIVE, SOLO_PASSIVE, DecisionKind, Observation, PlayerState, compile_sheet
from clever.engine.game import EXTRA_DIE_ACTION, REROLL_ACTION, RETURN_ACTION, ROLLS_PER_TURN
from clever.sheets import ACTION, ANY, CHOICE, FOX, MARK, Bonus, Sheet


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
    # Later mechanics (not tuned yet; the first game uses none of them).
    return_die: float = 2.0  # an unused return while there are rolls left
    return_use: float = 0.4  # returns usable per own roll still to come
    skip_cost: float = 1.0  # picks per field on a track that allows skipping
    pair_high: float = 4.2  # the expected first number of a pair (scored minus the second)
    pair_low: float = 2.4  # the expected second number of a pair
    chain_cost: float = 1.5  # picks per chain field (lower / higher)
    chain_one_cost: float = 2.6  # picks per chain field (exactly one lower / higher)
    region_cost: float = 1.0  # picks per region


# How much a last number on an increasing track blocks the next (1-6; 6 resets, an X blocks nothing).
BLOCK = {1: 0.0, 2: 0.08, 3: 0.2, 4: 0.4, 5: 0.7, 6: 0.0}


def block(order: str, last: int) -> float:
    """How much a track's last number blocks the next entries, by the track's order."""
    if order == 'increasing':
        return BLOCK.get(last, 0.0)
    if order == 'decreasing':
        return BLOCK.get(7 - last, 0.0)
    if order == 'not_decreasing':
        return 0.5 * BLOCK.get(last, 0.0)
    return 0.5 * BLOCK.get(7 - last, 0.0)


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
        elif obs.decision is DecisionKind.RETURN:  # only ever the active player, before its next roll
            rolls += ROLLS_PER_TURN - obs.roll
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
        self.double = area.marks == 2


class _Track:
    def __init__(self, area: TrackArea, w: Weights) -> None:
        self.area = area
        if area.increasing:
            costs = [w.increasing_cost] * area.size
            means = [w.increasing_mean] * area.size
        elif area.order is not None:
            costs = [w.increasing_cost] * area.size
            means = [w.increasing_mean if 'increasing' in area.order else w.sum_mean] * area.size
        else:
            costs = [(6 / (7 - min(6, m))) ** w.minimum_softness for m in area.minimums]
            means = [w.sum_mean * mult for mult in area.multipliers]
        if area.skip:
            costs = [w.skip_cost] * area.size
        self.costs = costs
        if area.scoring == 'pairs':
            means = [(w.pair_high if f % 2 == 0 else -w.pair_low) * m for f, m in enumerate(area.multipliers)]
        self.means = means if area.scoring in ('sum', 'pairs') else [0.0] * area.size
        if area.value_points:
            extra = sum(area.value_points.values()) / 6
            self.means = [m + extra for m in self.means]
        self.last_points = [0, *area.points] if area.scoring == 'last' else None
        self.count_points = area.count_points if area.scoring == 'count' else None


class _Chain:
    def __init__(self, area: ChainArea, w: Weights) -> None:
        self.area = area
        self.cost = w.chain_one_cost if area.step == 'one' else w.chain_cost
        self.sides = tuple(tuple(side) for side in area.sides)


class _Regions:
    def __init__(self, area: RegionsArea) -> None:
        self.area = area


Model = _Grid | _Track | _Chain | _Regions


def room(model: Model | None, state: list[int]) -> int:
    """The entries an area can still take: free fields (two per field with two marks; regions: unmarked ones)."""
    if isinstance(model, _Grid) and model.double:
        return 2 * state.count(EMPTY) + state.count(CIRCLE)
    if isinstance(model, _Regions):
        area = model.area
        return sum(1 for letter in area.region_letters if not area.marked(state, letter))
    return state.count(EMPTY)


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
        self.models: dict[str, Model | None] = {}
        for area_id, area in self.areas.items():
            if isinstance(area, GridArea):
                self.models[area_id] = _Grid(area)
            elif isinstance(area, TrackArea):
                self.models[area_id] = _Track(area, self.w)
            elif isinstance(area, ChainArea):
                self.models[area_id] = _Chain(area, self.w)
            elif isinstance(area, RegionsArea):
                self.models[area_id] = _Regions(area)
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
                if self._track_extras(model.area):
                    tables.fields[area_id] = [
                        value + self._track_extra(model.area, f, clock)
                        for f, value in enumerate(tables.fields[area_id])
                    ]
            elif isinstance(model, _Chain):
                tables.fields[area_id] = [self.bonus_value(b, clock) for b in model.area.bonuses]
            elif isinstance(model, _Regions):
                area = model.area
                tables.fields[area_id] = [
                    self.bonus_value(area.region_bonuses.get(letter), clock) for letter in area.region_letters
                ]
        self._tables = tables
        return tables

    @staticmethod
    def _track_extras(area: TrackArea) -> bool:
        """Whether a track has later mechanics that change its fields' values."""
        return bool(area.pair_bonuses or area.value_bonuses or any(t is not None for t in area.bonus_minimums))

    def _track_extra(self, area: TrackArea, field: int, clock: Clock) -> float:
        """What a track's later mechanics add to a field: bonuses between fields, number effects, thresholds."""
        extra = 0.0
        if field > 0 and area.pair_bonuses:
            extra += self.bonus_value(area.pair_bonuses[field - 1], clock)
        extra += sum(self.bonus_value(bonus, clock) for bonus in area.value_bonuses.values()) / 6
        threshold = area.bonus_minimums[field]
        if threshold is not None and area.bonuses[field] is not None:  # the bonus only for a high enough number
            extra -= self.bonus_value(area.bonuses[field], clock) * (1 - max(0, 7 - threshold) / 6)
        return extra

    # ------------------------------------------------------------------ bonuses and actions

    def action_value(self, action: str, clock: Clock) -> float:
        """The value of one more unused action of a kind."""
        if action == REROLL_ACTION:
            return self.w.reroll if clock.rolls_left > 0 else 0.0
        if action == EXTRA_DIE_ACTION:
            return self.w.extra_die if clock.parts_left > 0 else 0.0
        if action == RETURN_ACTION:
            return self.w.return_die if clock.rolls_left > 0 else 0.0
        return 0.0

    def bonus_value(self, bonus: Bonus | None, clock: Clock) -> float:
        """A rough value of a bonus still to earn (for potentials)."""
        if bonus is None:
            return 0.0
        if bonus.kind == FOX:
            return self.w.fox_potential * clock.remaining
        if bonus.kind == ACTION:
            return self.action_value(str(bonus.action), clock)
        if bonus.kind in (MARK, ANY):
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
        if RETURN_ACTION in player.earned:
            returns = player.available(RETURN_ACTION)
            if returns and clock.rolls_left:
                value += w.return_die * min(returns, w.return_use * clock.rolls_left)
        return value

    # ------------------------------------------------------------------ the sheet

    def area_values(self, player: PlayerState, clock: Clock) -> dict[str, float]:
        """The projected final value of every area."""
        w = self.w
        states = player.areas
        free = {area_id: room(self.models[area_id], state) for area_id, state in states.items()}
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
                elif isinstance(model, _Track):
                    value = self._track(model, state, budgets[area_id], tables.fields[area_id])
                elif isinstance(model, _Chain):
                    value = self._chain(model, state, budgets[area_id], tables.fields[area_id])
                else:
                    value = self._regions(model, state, free[area_id], budgets[area_id], tables.fields[area_id])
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
        if model.double:  # circle, then cross: a free field is circled with about twice the chance
            if model.count_points is not None:
                crosses = state.count(CROSS)
                expected = crosses + fill * state.count(CIRCLE) + fill * fill * state.count(EMPTY)
                value += interpolate(model.count_points, expected) - model.count_points[crosses]
            fill = min(self.w.fill_cap, 2 * fill)
        elif model.count_points is not None:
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
        first_reach = 0.0
        for f in range(start, area.size):
            cost = model.costs[f]
            reach = 1.0 if left >= cost else left / cost
            if reach <= 0:
                break
            if f == start:
                first_reach = reach
            left -= cost
            reached += reach
            value += reach * fields[f]
        if model.last_points is not None:
            value += interpolate(model.last_points, reached) - model.last_points[start]
        if model.count_points is not None:
            entered = area.entered(state)
            value += interpolate(model.count_points, entered + reached - start) - model.count_points[entered]
        if area.scoring == 'pairs' and start % 2 and start < area.size:  # a pair's first number counts once completed
            value += max(state[start - 1], 0) * first_reach
        if area.increasing and start and start < area.size and budget > 0:
            last = state[start - 1]
            if last != area.reset_after:  # a high last number blocks the entries still to come
                value -= self.w.increasing_block * BLOCK.get(last, 0.0) * min(1.0, budget)
        elif area.order is not None and not area.increasing and start < area.size and budget > 0:
            last = area._previous(state, start)
            if last and last != area.reset_after:
                value -= self.w.increasing_block * block(area.order, last) * min(1.0, budget)
        return value

    def _chain(self, model: _Chain, state: list[int], budget: float, bonuses: list[float]) -> float:
        """Both sides share the entries by their free fields; ``ends``: the points at the expected outer fields."""
        area = model.area
        value = float(area.score(state))
        free_by_side = [[f for f in side if state[f] == EMPTY] for side in model.sides]
        free = sum(len(fs) for fs in free_by_side)
        span = area.value_range
        mean = (span.start + span.stop - 1) / 2
        for side, free_fields in zip(model.sides, free_by_side, strict=True):
            if not free_fields:
                continue
            left = budget * len(free_fields) / free
            reached = 0.0
            for f in free_fields:
                reach = 1.0 if left >= model.cost else left / model.cost
                if reach <= 0:
                    break
                left -= model.cost
                reached += reach
                value += reach * (bonuses[f] + (mean if area.scoring == 'sum' else 0.0))
            if area.scoring == 'ends':
                filled = len(side) - len(free_fields)
                points = [0, *(area.points[f] for f in side)]
                value += interpolate(points, filled + reached) - points[filled]
        return value

    def _regions(self, model: _Regions, state: list[int], free: int, budget: float, bonuses: list[float]) -> float:
        """The table at the expected regions marked; columns and region bonuses by the chance of getting them."""
        area = model.area
        value = float(area.score(state))
        fill = min(self.w.fill_cap, budget / self.w.region_cost / free)
        marked = len(area.region_letters) - free
        if area.count_points is not None:
            value += interpolate(area.count_points, marked + fill * free) - area.count_points[marked]
        for i, letter in enumerate(area.region_letters):
            if not area.marked(state, letter):
                value += fill * bonuses[i]
        for points, cells in zip(area.column_points, area.column_cells, strict=True):
            if points:
                missing = {area.letters[f] for f in cells if state[f] == EMPTY}
                if missing:
                    value += points * fill ** len(missing)
        return value
