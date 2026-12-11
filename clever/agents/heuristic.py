"""``heuristic``: one move ahead with the projected final score (:mod:`clever.agents.value`).

On top of the value of the sheet after a move, an active pick is credited with the dice it leaves
for the turn's later rolls (taking a high die early sends every lower one to the platter), and a
reroll is rated by sampling outcomes of the pool: the mean of the best pick in each, minus the
reroll spent. A return (bringing a die back from the platter before a roll) is rated the same way:
the next roll with and without the die, on the same samples, minus the return spent.
"""

from __future__ import annotations

import random

from clever.agents.value import Evaluator, Weights
from clever.agents.valued import ValuedAgent
from clever.engine import POOL, Action, Observation, PlayerState, compile_sheet, pick_actions
from clever.engine.game import REROLL_ACTION, RETURN_ACTION, ROLLS_PER_TURN
from clever.sheets import Sheet


class HeuristicAgent(ValuedAgent):
    """Maximises the projected final score, with a dice economy for active picks and sampled rerolls.

    Args:
        weights: the value function's constants (:class:`~clever.agents.value.Weights`).
        reroll_samples: outcomes sampled to rate a reroll.
        seed: seeds the reroll samples (re-seeded by :meth:`reset`).
    """

    name = 'heuristic'

    def __init__(self, weights: Weights | None = None, reroll_samples: int = 8, seed: int | None = None) -> None:
        super().__init__()
        self.weights = weights if weights is not None else Weights()
        self.reroll_samples = reroll_samples
        self.rng = random.Random(seed)
        self.evaluator: Evaluator | None = None
        self._evaluator_sheet: Sheet | None = None

    def reset(self, seed: int | None = None) -> None:
        self.rng.seed(seed)

    def prepare(self, obs: Observation) -> None:
        super().prepare(obs)
        if obs.sheet is not self._evaluator_sheet:
            self.evaluator = Evaluator(obs.sheet, self.weights)
            self._evaluator_sheet = obs.sheet

    def measure(self, player: PlayerState) -> float:
        assert self.evaluator is not None and self.clock is not None
        return self.evaluator.value(player, self.clock)

    def turn_value(self, obs: Observation, action: Action, values: dict[str, int]) -> float:
        pool = [die for die, (_, where) in obs.dice.items() if where == POOL]
        return self.economy(action, pool, values, ROLLS_PER_TURN - obs.roll)

    def economy(self, action: Action, pool: list[str], values: dict[str, int], rolls_left: int) -> float:
        """The value of the dice a pick from ``pool`` leaves for the ``rolls_left`` rolls after it."""
        if rolls_left <= 0:
            return 0.0
        face = values[action.die]  # type: ignore[index]
        left = sum(1 for die in pool if die != action.die and values[die] >= face)
        w = self.weights
        return w.economy * sum(1 - w.economy_decay ** (left - i) for i in range(rolls_left) if left > i)

    def return_value(
        self, obs: Observation, base: PlayerState, die: str, values: dict[str, int], before: float
    ) -> float:
        spent = base.copy()
        spent.spend(RETURN_ACTION)
        cost = self.measure(spent) - before
        pool = [d for d, (_, where) in obs.dice.items() if where == POOL]
        later = ROLLS_PER_TURN - obs.roll - 1  # rolls after the next one
        compiled = compile_sheet(obs.sheet)
        gain = 0.0
        for _ in range(self.reroll_samples):
            rolled = dict(values)
            for d in (*pool, die):
                rolled[d] = self.rng.randint(1, 6)
            with_die = [*pool, die]
            best_with = max(
                (
                    self.pick(base, pick, rolled) - before + self.economy(pick, with_die, rolled, later)
                    for pick in pick_actions(compiled, base.areas, with_die, rolled)
                ),
                default=0.0,
            )
            best_without = max(
                (
                    self.pick(base, pick, rolled) - before + self.economy(pick, pool, rolled, later)
                    for pick in pick_actions(compiled, base.areas, pool, rolled)
                ),
                default=0.0,
            )
            gain += max(best_with, 0.0) - max(best_without, 0.0)
        return cost + gain / self.reroll_samples

    def reroll_value(self, obs: Observation, base: PlayerState, values: dict[str, int], before: float) -> float:
        pool = [die for die, (_, where) in obs.dice.items() if where == POOL]
        spent = base.copy()
        spent.spend(REROLL_ACTION)
        nothing = self.measure(spent) - before  # if no die can be used after the reroll
        compiled = compile_sheet(obs.sheet)
        total = 0.0
        for _ in range(self.reroll_samples):
            rolled = dict(values)
            for die in pool:
                rolled[die] = self.rng.randint(1, 6)
            best = nothing
            for pick in pick_actions(compiled, base.areas, pool, rolled):
                value = self.pick(spent, pick, rolled) - before + self.turn_value(obs, pick, rolled)
                best = max(best, value)
            total += best
        return total / self.reroll_samples
