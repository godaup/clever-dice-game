"""``lookahead``: expectimax over the next roll, with the heuristic at the leaves.

At an active pick before the turn's last roll, the agent rates every legal action one move deep
(:class:`~clever.agents.heuristic.HeuristicAgent`) and keeps the best few, plus a reroll if it has
one. For each candidate and each of a set of sampled rolls it forks the game
(:meth:`~clever.engine.Position.fork`), plays the candidate, lets the engine roll the sampled dice
and plays the rest of its active turn with the heuristic (without rerolls). Every candidate is then
valued at the same moment, the end of the turn, by the sheet's projected final score; the
candidate with the best mean wins. (Valuing each at its own next decision instead compares
projections from different moments, which the value function is not calibrated for: it did no
better than the heuristic.)

Every candidate sees the same sampled values per die colour (common random numbers), so their
comparison is not swamped by the sampling noise. Every other decision is the heuristic's.
This is possible only because nothing in the game is hidden: the fork is the real position.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from clever.agents.heuristic import HeuristicAgent
from clever.agents.value import Clock, Weights, own_sheet
from clever.engine import ACTIVE, Action, ActionKind, DecisionKind, Observation, Position, RandomDice, Roll
from clever.engine.game import ROLLS_PER_TURN


class SampledDice:
    """The first roll shows fixed values per die colour; later rolls come from a seeded RNG."""

    def __init__(self, values: dict[str, int], seed: int) -> None:
        self.values: dict[str, int] | None = values
        self.later = RandomDice(seed)

    def roll(self, dice: Sequence[str]) -> Roll:
        if self.values is None:
            return self.later.roll(dice)
        values, self.values = self.values, None
        return [(die, values[die]) for die in dice]


class LookaheadAgent(HeuristicAgent):
    """Expectimax over the next roll for active picks; the heuristic everywhere else.

    Args:
        weights: the heuristic's value function constants.
        candidates: how many of the heuristic's best actions are searched (a reroll is added).
        samples: sampled rolls per candidate.
        seed: seeds the samples (re-seeded by :meth:`reset`).
    """

    name = 'lookahead'
    needs_position = True

    def __init__(
        self, weights: Weights | None = None, candidates: int = 4, samples: int = 24, seed: int | None = None
    ) -> None:
        super().__init__(weights=weights, seed=seed)
        self.candidates = candidates
        self.samples = samples

    def decide(self, observation: Observation) -> Action:
        obs = observation
        if obs.decision is not DecisionKind.ACTIVE_PICK or obs.roll >= ROLLS_PER_TURN or obs.position is None:
            return super().decide(obs)
        rated = self.rate(obs, rerolls=False)
        rerolls = [action for value, action in rated if action.kind is ActionKind.REROLL]
        picks = sorted(((v, a) for v, a in rated if a.kind is not ActionKind.REROLL), key=lambda va: -va[0])
        shortlist = [action for _, action in picks[: self.candidates]] + rerolls
        if len(shortlist) == 1:
            return shortlist[0]
        dice = list(obs.dice)
        samples = [
            ({die: self.rng.randint(1, 6) for die in dice}, self.rng.getrandbits(32)) for _ in range(self.samples)
        ]
        best, best_value = shortlist[0], -math.inf
        for action in shortlist:
            value = sum(self._leaf(obs.position, obs.seat, action, v, s) for v, s in samples) / len(samples)
            if value > best_value:
                best, best_value = action, value
        return best

    def _leaf(self, position: Position, seat: int, action: Action, values: dict[str, int], seed: int) -> float:
        """The projected value of the sheet at the end of the turn, after ``action`` and a sampled roll.

        The fork plays the rest of the active turn with the heuristic (without rerolls).
        """
        game = position.fork(dice=SampledDice(values, seed))
        decision = game.step({seat: action})
        while decision is not None and decision.seats == (seat,) and game.part == ACTIVE:
            obs = game.observe(seat)
            rated = self.rate(obs, rerolls=False)
            choice = max((pair for pair in rated if not math.isnan(pair[0])), key=lambda pair: pair[0])[1]
            decision = game.step({seat: choice})
        if game.finished:
            return float(game.scores()[seat].total)
        return self._value(game.observe(seat))

    def _value(self, obs: Observation) -> float:
        """The projected final score of the seat's sheet as the game stands."""
        self.prepare(obs)
        assert self.evaluator is not None
        return self.evaluator.value(own_sheet(obs), Clock.of(obs))
