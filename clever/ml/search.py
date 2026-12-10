"""``neural-search``: expectimax over the next roll on forks of the game, guided by a trained network.

At an active pick before the turn's last roll, :class:`SearchAgent`

1. takes the ``candidates`` most likely legal actions under the network's policy, plus a reroll if
   it has one and it is not among them;
2. samples ``samples`` rolls (values per die colour, plus a seed for the rolls after them), the same
   for every candidate (common random numbers, so their comparison is not swamped by dice noise);
3. plays each candidate on a fork of the real position (:meth:`~clever.engine.Position.fork`), lets
   the engine roll the sampled dice, and plays on with the network's most likely actions, for every
   seat, up to the searching seat's next decision outside its active turn (or, with ``to_end``, to
   the end of the game);
4. values each rollout by the seat's margin there (the own score minus the opponents' mean; solo:
   the own score) plus the network's value estimate of the rest, which is the same quantity's
   remainder (nothing at the end of the game);
5. keeps the policy's first choice unless another candidate beats it on the same dice by more than
   ``confidence`` standard errors of the paired differences, and then plays the best such one.

Step 5 matters: the policy is already strong, and the best mean of a few near-equal candidates over
a few sampled rolls is mostly noise (choosing it outright cost the bundled network about 10 points
solo). All rollouts advance in lockstep, so each step is one batched network call. Every other
decision is the network's. Search is exact up to the sampled dice, as nothing in the game is hidden.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from clever.agents.lookahead import SampledDice
from clever.engine import ACTIVE, Action, ActionKind, DecisionKind, DecisionPoint, Game, Observation, Position
from clever.engine.game import ROLLS_PER_TURN
from clever.env import ActionSpace, FlatEncoder
from clever.ml.agent import NeuralAgent
from clever.ml.imitation import margin
from clever.ml.model import VALUE_SCALE


@dataclass
class _Rollout:
    candidate: int
    game: Game
    decision: DecisionPoint | None
    value: float | None = None


class SearchAgent(NeuralAgent):
    """Network-guided expectimax over the next roll (see the module docstring).

    Args:
        checkpoint: the network (default: the bundled one).
        candidates: how many of the policy's most likely actions are searched (a reroll is added).
        samples: sampled rolls per candidate.
        confidence: standard errors by which a candidate must beat the policy's first choice (0: the
            best mean wins).
        to_end: play every rollout to the end of the game instead of using the value head.
        seed: seeds the samples (re-seeded by :meth:`reset`).
        device: the torch device.
    """

    name = 'neural-search'
    needs_position = True

    def __init__(
        self,
        checkpoint: str | None = None,
        *,
        candidates: int = 4,
        samples: int = 16,
        confidence: float = 2.0,
        to_end: bool = True,
        seed: int | None = None,
        device: str = 'cpu',
        **kwargs: object,
    ) -> None:
        super().__init__(checkpoint, seed=seed, device=device, **kwargs)  # type: ignore[arg-type]
        self.candidates = candidates
        self.samples = samples
        self.confidence = confidence
        self.to_end = to_end

    def decide(self, observation: Observation) -> Action:
        obs = observation
        if obs.decision is not DecisionKind.ACTIVE_PICK or obs.roll >= ROLLS_PER_TURN or obs.position is None:
            return super().decide(obs)
        ranked = [action for action, _ in self.policy(obs)]
        shortlist = ranked[: self.candidates]
        shortlist += [a for a in ranked[self.candidates :] if a.kind is ActionKind.REROLL]
        if len(shortlist) == 1:
            return shortlist[0]
        values = self.rollouts(obs.position, obs.seat, shortlist)
        best, best_gain = 0, 0.0
        n = self.samples
        for k in range(1, len(shortlist)):
            diffs = [a - b for a, b in zip(values[k], values[0], strict=True)]
            gain = sum(diffs) / n
            spread = math.sqrt(sum((d - gain) ** 2 for d in diffs) / (n - 1)) if n > 1 else math.inf
            if gain - self.confidence * spread / math.sqrt(n) > 0 and gain > best_gain:
                best, best_gain = k, gain
        return shortlist[best]

    def search(self, position: Position, seat: int, actions: Sequence[Action]) -> list[float]:
        """The mean value of each action over the sampled rolls (expected final margin, in points)."""
        return [sum(values) / len(values) for values in self.rollouts(position, seat, actions)]

    def rollouts(self, position: Position, seat: int, actions: Sequence[Action]) -> list[list[float]]:
        """Per action, its value on each sampled roll (the same rolls for every action)."""
        dice = list(position.sheet.dice)
        draws = [({die: self.rng.randint(1, 6) for die in dice}, self.rng.getrandbits(32)) for _ in range(self.samples)]
        rollouts: list[_Rollout] = []
        for k, action in enumerate(actions):
            for values, seed in draws:
                game = position.fork(dice=SampledDice(values, seed))
                rollouts.append(_Rollout(k, game, game.step({seat: action})))
        space, encoder = self._space, self._encoder
        assert space is not None and encoder is not None
        open_ = [r for r in rollouts if not self._settle(r, seat)]
        while open_:
            requests = [(r, s) for r in open_ for s in r.decision.seats]  # type: ignore[union-attr]
            moves = self._act(space, encoder, [(r.game, s) for r, s in requests])
            answers: dict[int, dict[int, Action]] = {}
            for (r, s), move in zip(requests, moves, strict=True):
                answers.setdefault(id(r), {})[s] = move
            for r in open_:
                r.decision = r.game.step(answers[id(r)])
            open_ = [r for r in open_ if not self._settle(r, seat)]
        leaves = [r for r in rollouts if r.game.decision is not None]
        if leaves:
            estimates = self._values(space, encoder, [r.game for r in leaves], seat)
            for r, estimate in zip(leaves, estimates, strict=True):
                assert r.value is not None
                r.value += estimate
        per_action: list[list[float]] = [[] for _ in actions]
        for r in rollouts:  # in sample order per candidate
            assert r.value is not None
            per_action[r.candidate].append(r.value)
        return per_action

    def _settle(self, r: _Rollout, seat: int) -> bool:
        """Whether the rollout has reached its leaf; then its margin so far is set."""
        game, decision = r.game, r.decision
        if decision is not None and (
            self.to_end or seat not in decision.seats or (game.part == ACTIVE and game.active == seat)
        ):
            return False
        r.value = margin(game, seat)
        return True

    def _act(self, space: ActionSpace, encoder: FlatEncoder, requests: Sequence[tuple[Game, int]]) -> list[Action]:
        """The network's most likely action for each (game, seat), in one batch."""
        x = torch.tensor([encoder.encode(game, seat) for game, seat in requests], device=self.device)
        mask = torch.tensor([space.mask(game.legal[seat]) for game, seat in requests], device=self.device)
        with torch.inference_mode():
            logits, _ = self.model(x, mask)
        return [space.actions[i] for i in logits.argmax(dim=1).tolist()]

    def _values(self, space: ActionSpace, encoder: FlatEncoder, games: Sequence[Game], seat: int) -> list[float]:
        """The network's value of each game for ``seat`` (deciding there), in points."""
        x = torch.tensor([encoder.encode(game, seat) for game in games], device=self.device)
        mask = torch.tensor([space.mask(game.legal[seat]) for game in games], device=self.device)
        with torch.inference_mode():
            _, value = self.model(x, mask)
        return [v / VALUE_SCALE for v in value.tolist()]
