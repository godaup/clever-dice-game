"""Agents that rate every legal action by a measure of their own sheet after it.

:class:`ValuedAgent` tries each action on a copy of the agent's sheet (with the engine's own entry
and placement rules), resolves the bonuses it earns (choosing each placement by the same measure,
a few levels deep) and plays the action with the best result. Subclasses supply the measure: the
points now (:class:`~clever.agents.baselines.GreedyAgent`) or the projected final score
(:class:`~clever.agents.heuristic.HeuristicAgent`), and may add the value of the dice left in the
turn and of rerolls.
"""

from __future__ import annotations

import math

from clever.agents.base import Agent
from clever.agents.value import Clock, own_sheet
from clever.areas import Area
from clever.engine import Action, ActionKind, DecisionKind, Observation, Placement, PlayerState, placements
from clever.engine.game import EXTRA_DIE_ACTION
from clever.engine.game import compile_sheet as _compile
from clever.sheets import ACTION, CHOICE, FOX, MARK, Bonus, Sheet

PLACEMENT_DEPTH = 2  # bonus placements chosen by trying them, this many chained bonuses deep


def placement_value(bonus: Bonus, area_id: str) -> int | None:
    """What a placement of ``bonus`` enters in an area: ``None`` for an X, else the number.

    As in the engine, a later option of a choice wins over an earlier one for the same area.
    """
    found: int | None = None
    for option in bonus.options if bonus.kind == CHOICE else (bonus,):
        if area_id in option.areas:
            found = None if option.kind == MARK else option.value
    return found


class ValuedAgent(Agent):
    """Plays the legal action whose result :meth:`measure` rates highest (ties: the first)."""

    name = 'valued'

    def __init__(self) -> None:
        self.sheet: Sheet | None = None
        self.areas: dict[str, Area] = {}
        self.clock: Clock | None = None

    # ------------------------------------------------------------------ hooks

    def prepare(self, obs: Observation) -> None:
        """Called once per decision before any measuring (set up per-sheet helpers here)."""
        if obs.sheet is not self.sheet:
            self.sheet = obs.sheet
            self.areas = _compile(obs.sheet).areas
        self.clock = Clock.of(obs)

    def measure(self, player: PlayerState) -> float:
        """How good the sheet is (higher is better)."""
        raise NotImplementedError

    def turn_value(self, obs: Observation, action: Action, values: dict[str, int]) -> float:
        """The value of the dice an active pick leaves for the turn's later rolls (default none)."""
        return 0.0

    def reroll_value(self, obs: Observation, base: PlayerState, values: dict[str, int], before: float) -> float:
        """The value of rerolling, relative to ``before`` (default: never reroll)."""
        return -math.inf

    def return_value(
        self, obs: Observation, base: PlayerState, die: str, values: dict[str, int], before: float
    ) -> float:
        """The value of bringing ``die`` back from the platter before the next roll (default: never)."""
        return -math.inf

    # ------------------------------------------------------------------ deciding

    def decide(self, observation: Observation) -> Action:
        rated = self.rate(observation)
        return max(rated, key=lambda pair: pair[0])[1]  # the first of the best

    def rate(self, obs: Observation, rerolls: bool = True) -> list[tuple[float, Action]]:
        """Every legal action with its value relative to doing nothing (``-inf``: never).

        Without ``rerolls``, a reroll is not rated (``nan``), for agents that rate it themselves.
        """
        self.prepare(obs)
        base = own_sheet(obs)
        before = self.measure(base)
        values = {die: value for die, (value, _) in obs.dice.items()}
        rated = []
        for action in obs.legal:
            kind = action.kind
            if kind is ActionKind.PICK:
                value = self.pick(base, action, values, obs.decision is DecisionKind.EXTRA_DIE) - before
                if obs.decision is DecisionKind.ACTIVE_PICK:
                    value += self.turn_value(obs, action, values)
            elif kind is ActionKind.PLACE:
                assert obs.bonus is not None and action.area is not None and action.field is not None
                number = action.value if action.value is not None else placement_value(obs.bonus, action.area)
                value = self.place(base, action.area, action.field, number) - before
            elif kind is ActionKind.REROLL:
                value = self.reroll_value(obs, base, values, before) if rerolls else math.nan
            elif kind is ActionKind.RETURN:
                assert action.die is not None
                value = self.return_value(obs, base, action.die, values, before)
            else:  # skip or stop: nothing changes (a hair above an action that gains nothing either)
                value = 1e-9
            rated.append((value, action))
        return rated

    # ------------------------------------------------------------------ trying moves

    def pick(self, base: PlayerState, action: Action, values: dict[str, int], extra_die: bool = False) -> float:
        """The measure after using a die as ``action`` says (spending an extra die if it is one)."""
        assert action.die is not None and action.area is not None and action.field is not None
        player = base.copy()
        if extra_die:
            player.spend(EXTRA_DIE_ACTION)
        area = self.areas[action.area]
        self.resolve(player, player.enter(area, action.field, area.die_value(action.die, values)), 0)
        return self.measure(player)

    def place(self, base: PlayerState, area_id: str, field: int, value: int | None, depth: int = 0) -> float:
        """The measure after entering ``value`` (``None``: an X) in a field, bonuses resolved."""
        player = base.copy()
        self.resolve(player, player.enter(self.areas[area_id], field, value), depth)
        return self.measure(player)

    def resolve(self, player: PlayerState, bonuses: list[Bonus], depth: int) -> None:
        """Resolve bonuses like the engine does, choosing placements by the measure."""
        queue = list(bonuses)
        while queue:
            bonus = queue.pop(0)
            if bonus.kind == FOX:
                player.add_fox()
            elif bonus.kind == ACTION:
                action = str(bonus.action)
                end = self.sheet.track_bonuses.get(action) if self.sheet is not None else None
                if player.unlock(action) and end is not None and player.earned[action] == player.tracks[action]:
                    queue.insert(0, end)
            else:
                options = placements(self.areas, player.areas, bonus)
                if not options:
                    continue
                area_id, f, value = self.choose(player, options, depth)
                queue[0:0] = player.enter(self.areas[area_id], f, value)

    def choose(self, player: PlayerState, options: list[Placement], depth: int) -> Placement:
        if len(options) == 1 or depth >= PLACEMENT_DEPTH:
            return options[0]
        return max(options, key=lambda o: self.place(player, o[0], o[1], o[2], depth + 1))
